# Paired OT-MFM comparison

Differences are OT minus reference. Each metric uses the same finite seed pairs for both means and their difference. OT versus IID is the primary comparison for the effect of OT pairing. Two-sided paired t intervals use at least two pairs. Relative differences use positive reference means and comparable nonnegative values. Runtime and ESS per second use verified exclusive-run pairs with matching per-metric timing scopes, environments, and budgets. Historical raw timings are retained in the run records. Frozen-chain comparisons require matching sampling protocols when available. Actual ODE work also requires matching solver settings. Read mode switching together with ESS and mode weight accuracy. Assessments apply to individual intervals without multiplicity adjustment.

## 4-mode (4-mode-k10 | frozen-v2 n16 b32 d64 q5)

Available runs include 1 original, 1 iid, 1 ot.

### OT versus IID (1 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **mmd** | 1/1 | 1 | 0.00214758 | 0.00167923 | 0.000468358 | +27.89% | — | Insufficient data |
| ksd_u | 1/1 | 1 | 0.00712137 | 0.00622843 | 0.000892945 | +14.34% | — | Insufficient data |
| ksd_v | 1/1 | 1 | 0.00747696 | 0.00657441 | 0.000902551 | +13.73% | — | Insufficient data |
| mode_weight_tv | 1/1 | 1 | 0.121094 | 0.0966797 | 0.0244141 | +25.25% | — | Insufficient data |

#### MCMC mixing and effective sample size

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ess_bulk_min | 1/1 | 1 | 144.474 | 119.403 | 25.0708 | +21.00% | — | Insufficient data |
| ess_bulk_median | 1/1 | 1 | 184.157 | 171.689 | 12.4683 | +7.26% | — | Insufficient data |
| ess_tail_min | 1/1 | 1 | 602.644 | 637.714 | -35.0703 | -5.50% | — | Insufficient data |
| ess_log_density | 1/1 | 1 | 741.861 | 747.642 | -5.78028 | -0.77% | — | Insufficient data |
| ess_log_density_tail | 1/1 | 1 | 855.965 | 730.024 | 125.941 | +17.25% | — | Insufficient data |
| ess_mode_min | 1/1 | 1 | 74.2858 | 88.8994 | -14.6136 | -16.44% | — | Insufficient data |
| ess_mode_tail_min | 1/1 | 1 | 74.2858 | 88.8994 | -14.6136 | -16.44% | — | Insufficient data |
| bulk_ess | 1/1 | 1 | 109.288 | 103.713 | 5.57504 | +5.38% | — | Insufficient data |
| tail_ess | 1/1 | 1 | 371.737 | 401.702 | -29.9652 | -7.46% | — | Insufficient data |
| rhat | 1/1 | 1 | 1.11068 | 1.11869 | -0.00801227 | — | — | Insufficient data |
| mode_switching_rate | 1/1 | 1 | 0.184524 | 0.194444 | -0.00992063 | -5.10% | — | Insufficient data |
| local_mode_switching_rate | 1/1 | 1 | 0 | 0 | 0 | — | — | Insufficient data |
| global_mode_switching_rate | 1/1 | 1 | 0.184524 | 0.194444 | -0.00992063 | -5.10% | — | Insufficient data |
| mode_switches | 1/1 | 1 | 186 | 196 | -10 | -5.10% | — | Insufficient data |
| global_acceptance | 1/1 | 1 | 0.308594 | 0.307617 | 0.000976562 | +0.32% | — | Insufficient data |

#### Computational sampling efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ess_per_sampling_second | 1/1 | 1 | 10.4563 | 6.10597 | 4.35036 | +71.25% | — | Insufficient data |
| ess_per_total_second | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| mode_ess_per_sampling_second | 1/1 | 1 | 5.37646 | 4.5461 | 0.830361 | +18.27% | — | Insufficient data |
| mode_ess_per_total_second | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |

#### ODE integration efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ode_steps_mean | 1/1 | 1 | 26.0658 | 35.6364 | -9.57064 | -26.86% | — | Insufficient data |
| ode_steps_median | 1/1 | 1 | 26 | 36.5 | -10.5 | -28.77% | — | Insufficient data |
| ode_steps_total | 1/1 | 1 | 80074 | 109475 | -29401 | -26.86% | — | Insufficient data |
| nfe_mean | 1/1 | 1 | 158.395 | 215.818 | -57.4238 | -26.61% | — | Insufficient data |
| nfe_median | 1/1 | 1 | 158 | 221 | -63 | -28.51% | — | Insufficient data |
| nfe_total | 1/1 | 1 | 486588 | 662994 | -176406 | -26.61% | — | Insufficient data |

#### Runtime breakdown

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| training_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| wall_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| assignment_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| frozen_setup_seconds | 1/1 | 1 | 1.07836 | 1.0462 | 0.0321605 | +3.07% | — | Insufficient data |
| frozen_compile_seconds | 1/1 | 1 | 3.50884 | 3.27254 | 0.236305 | +7.22% | — | Insufficient data |
| frozen_burnin_seconds | 1/1 | 1 | 6.94806 | 9.66476 | -2.71671 | -28.11% | — | Insufficient data |
| frozen_sampling_seconds | 1/1 | 1 | 13.8169 | 19.5551 | -5.73823 | -29.34% | — | Insufficient data |
| end_to_end_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |

### OT versus ORIGINAL (1 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **mmd** | 1/1 | 1 | 0.00214758 | 0.00181154 | 0.000336043 | +18.55% | — | Insufficient data |
| ksd_u | 1/1 | 1 | 0.00712137 | 0.00516057 | 0.00196081 | +38.00% | — | Insufficient data |
| ksd_v | 1/1 | 1 | 0.00747696 | 0.00550866 | 0.0019683 | +35.73% | — | Insufficient data |
| mode_weight_tv | 1/1 | 1 | 0.121094 | 0.116211 | 0.00488281 | +4.20% | — | Insufficient data |

#### MCMC mixing and effective sample size

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ess_bulk_min | 1/1 | 1 | 144.474 | 177.374 | -32.9001 | -18.55% | — | Insufficient data |
| ess_bulk_median | 1/1 | 1 | 184.157 | 201.104 | -16.9469 | -8.43% | — | Insufficient data |
| ess_tail_min | 1/1 | 1 | 602.644 | 740.203 | -137.559 | -18.58% | — | Insufficient data |
| ess_log_density | 1/1 | 1 | 741.861 | 802.378 | -60.5165 | -7.54% | — | Insufficient data |
| ess_log_density_tail | 1/1 | 1 | 855.965 | 831.245 | 24.72 | +2.97% | — | Insufficient data |
| ess_mode_min | 1/1 | 1 | 74.2858 | 127.426 | -53.1397 | -41.70% | — | Insufficient data |
| ess_mode_tail_min | 1/1 | 1 | 74.2858 | 127.426 | -53.1397 | -41.70% | — | Insufficient data |
| bulk_ess | 1/1 | 1 | 109.288 | 130.704 | -21.4159 | -16.39% | — | Insufficient data |
| tail_ess | 1/1 | 1 | 371.737 | 447.466 | -75.7293 | -16.92% | — | Insufficient data |
| rhat | 1/1 | 1 | 1.11068 | 1.10339 | 0.00728895 | — | — | Insufficient data |
| mode_switching_rate | 1/1 | 1 | 0.184524 | 0.190476 | -0.00595238 | -3.12% | — | Insufficient data |
| local_mode_switching_rate | 1/1 | 1 | 0 | 0 | 0 | — | — | Insufficient data |
| global_mode_switching_rate | 1/1 | 1 | 0.184524 | 0.190476 | -0.00595238 | -3.12% | — | Insufficient data |
| mode_switches | 1/1 | 1 | 186 | 192 | -6 | -3.12% | — | Insufficient data |
| global_acceptance | 1/1 | 1 | 0.308594 | 0.318359 | -0.00976562 | -3.07% | — | Insufficient data |

#### Computational sampling efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ess_per_sampling_second | 1/1 | 1 | 10.4563 | 9.91987 | 0.53646 | +5.41% | — | Insufficient data |
| ess_per_total_second | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| mode_ess_per_sampling_second | 1/1 | 1 | 5.37646 | 7.12645 | -1.74999 | -24.56% | — | Insufficient data |
| mode_ess_per_total_second | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |

#### ODE integration efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ode_steps_mean | 1/1 | 1 | 26.0658 | 35.8203 | -9.75456 | -27.23% | — | Insufficient data |
| ode_steps_median | 1/1 | 1 | 26 | 37 | -11 | -29.73% | — | Insufficient data |
| ode_steps_total | 1/1 | 1 | 80074 | 110040 | -29966 | -27.23% | — | Insufficient data |
| nfe_mean | 1/1 | 1 | 158.395 | 216.922 | -58.5273 | -26.98% | — | Insufficient data |
| nfe_median | 1/1 | 1 | 158 | 224 | -66 | -29.46% | — | Insufficient data |
| nfe_total | 1/1 | 1 | 486588 | 666384 | -179796 | -26.98% | — | Insufficient data |

#### Runtime breakdown

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| training_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| wall_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| frozen_setup_seconds | 1/1 | 1 | 1.07836 | 1.02538 | 0.0529738 | +5.17% | — | Insufficient data |
| frozen_compile_seconds | 1/1 | 1 | 3.50884 | 3.22062 | 0.288218 | +8.95% | — | Insufficient data |
| frozen_burnin_seconds | 1/1 | 1 | 6.94806 | 9.4062 | -2.45815 | -26.13% | — | Insufficient data |
| frozen_sampling_seconds | 1/1 | 1 | 13.8169 | 17.8806 | -4.06379 | -22.73% | — | Insufficient data |
| end_to_end_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |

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
| ess_per_sampling_second | 1/1 | 1 | 7.55155 | 8.48537 | -0.933818 | -11.01% | — | Insufficient data |
| ess_per_total_second | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| mode_ess_per_sampling_second | 1/1 | 1 | 4.19302 | 5.86995 | -1.67693 | -28.57% | — | Insufficient data |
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
| frozen_setup_seconds | 1/1 | 1 | 1.02586 | 1.04134 | -0.0154839 | -1.49% | — | Insufficient data |
| frozen_compile_seconds | 1/1 | 1 | 3.22277 | 3.32138 | -0.0986008 | -2.97% | — | Insufficient data |
| frozen_burnin_seconds | 1/1 | 1 | 9.956 | 9.55908 | 0.396919 | +4.15% | — | Insufficient data |
| frozen_sampling_seconds | 1/1 | 1 | 19.8293 | 18.4111 | 1.41824 | +7.70% | — | Insufficient data |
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
| ess_per_sampling_second | 1/1 | 1 | 7.55155 | 12.7078 | -5.15629 | -40.58% | — | Insufficient data |
| ess_per_total_second | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| mode_ess_per_sampling_second | 1/1 | 1 | 4.19302 | 8.44454 | -4.25152 | -50.35% | — | Insufficient data |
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
| frozen_setup_seconds | 1/1 | 1 | 1.02586 | 0.98663 | 0.039231 | +3.98% | — | Insufficient data |
| frozen_compile_seconds | 1/1 | 1 | 3.22277 | 3.17146 | 0.0513187 | +1.62% | — | Insufficient data |
| frozen_burnin_seconds | 1/1 | 1 | 9.956 | 9.4282 | 0.527802 | +5.60% | — | Insufficient data |
| frozen_sampling_seconds | 1/1 | 1 | 19.8293 | 18.4628 | 1.36655 | +7.40% | — | Insufficient data |
| end_to_end_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |

## gaussian-mixture (16-mode-k10 | frozen-v2 n16 b32 d64 q5)

Available runs include 0 original, 1 iid, 1 ot.

### OT versus IID (1 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **mmd** | 1/1 | 1 | 0.00346549 | 0.00315305 | 0.000312435 | +9.91% | — | Insufficient data |
| ksd_u | 1/1 | 1 | 0.0115645 | 0.00583814 | 0.00572633 | +98.08% | — | Insufficient data |
| ksd_v | 1/1 | 1 | 0.0119709 | 0.00622765 | 0.00574326 | +92.22% | — | Insufficient data |
| mode_weight_tv | 1/1 | 1 | 0.0974286 | 0.0808031 | 0.0166255 | +20.58% | — | Insufficient data |

#### MCMC mixing and effective sample size

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ess_bulk_min | 1/1 | 1 | 139.053 | 124.976 | 14.0769 | +11.26% | — | Insufficient data |
| ess_bulk_median | 1/1 | 1 | 155.744 | 131.353 | 24.3917 | +18.57% | — | Insufficient data |
| ess_tail_min | 1/1 | 1 | 172.893 | 210.551 | -37.6578 | -17.89% | — | Insufficient data |
| ess_log_density | 1/1 | 1 | 503.221 | 523.247 | -20.0265 | -3.83% | — | Insufficient data |
| ess_log_density_tail | 1/1 | 1 | 767.902 | 721.876 | 46.0263 | +6.38% | — | Insufficient data |
| ess_mode_min | 1/1 | 1 | 87.3679 | 73.7013 | 13.6666 | +18.54% | — | Insufficient data |
| ess_mode_tail_min | 1/1 | 1 | 87.3679 | 73.7013 | 13.6666 | +18.54% | — | Insufficient data |
| bulk_ess | 1/1 | 1 | 118.321 | 88.0943 | 30.2268 | +34.31% | — | Insufficient data |
| tail_ess | 1/1 | 1 | 120.618 | 132.799 | -12.1808 | -9.17% | — | Insufficient data |
| rhat | 1/1 | 1 | 1.1011 | 1.15006 | -0.0489562 | — | — | Insufficient data |
| mode_switching_rate | 1/1 | 1 | 0.329365 | 0.343254 | -0.0138889 | -4.05% | — | Insufficient data |
| local_mode_switching_rate | 1/1 | 1 | 0.0531746 | 0.0458333 | 0.00734127 | +16.02% | — | Insufficient data |
| global_mode_switching_rate | 1/1 | 1 | 0.244048 | 0.275794 | -0.031746 | -11.51% | — | Insufficient data |
| mode_switches | 1/1 | 1 | 332 | 346 | -14 | -4.05% | — | Insufficient data |
| global_acceptance | 1/1 | 1 | 0.297852 | 0.318359 | -0.0205078 | -6.44% | — | Insufficient data |

#### Computational sampling efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ess_per_sampling_second | 1/1 | 1 | 7.54032 | 5.95911 | 1.5812 | +26.53% | — | Insufficient data |
| ess_per_total_second | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| mode_ess_per_sampling_second | 1/1 | 1 | 4.73764 | 3.51423 | 1.22341 | +34.81% | — | Insufficient data |
| mode_ess_per_total_second | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |

#### ODE integration efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ode_steps_mean | 1/1 | 1 | 39.3092 | 49.3652 | -10.056 | -20.37% | — | Insufficient data |
| ode_steps_median | 1/1 | 1 | 37 | 48.5 | -11.5 | -23.71% | — | Insufficient data |
| ode_steps_total | 1/1 | 1 | 120758 | 151650 | -30892 | -20.37% | — | Insufficient data |
| nfe_mean | 1/1 | 1 | 237.855 | 298.191 | -60.3359 | -20.23% | — | Insufficient data |
| nfe_median | 1/1 | 1 | 224 | 293 | -69 | -23.55% | — | Insufficient data |
| nfe_total | 1/1 | 1 | 730692 | 916044 | -185352 | -20.23% | — | Insufficient data |

#### Runtime breakdown

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| training_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| wall_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| assignment_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| frozen_setup_seconds | 1/1 | 1 | 1.08512 | 1.02317 | 0.0619501 | +6.05% | — | Insufficient data |
| frozen_compile_seconds | 1/1 | 1 | 3.28777 | 3.30197 | -0.0141966 | -0.43% | — | Insufficient data |
| frozen_burnin_seconds | 1/1 | 1 | 10.0785 | 11.0441 | -0.965597 | -8.74% | — | Insufficient data |
| frozen_sampling_seconds | 1/1 | 1 | 18.4412 | 20.9722 | -2.531 | -12.07% | — | Insufficient data |
| end_to_end_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |

### OT versus ORIGINAL (0 common seeds)

No paired runs yet.

## gaussian-mixture (16-mode-k5000 | frozen-v2 n16 b32 d64 q5)

Available runs include 1 original, 1 iid, 1 ot.

### OT versus IID (1 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **mmd** | 1/1 | 1 | 0.0142031 | 0.0158221 | -0.00161895 | -10.23% | — | Insufficient data |
| ksd_u | 1/1 | 1 | 0.00644005 | 0.00474013 | 0.00169992 | +35.86% | — | Insufficient data |
| ksd_v | 1/1 | 1 | 0.00681625 | 0.00509277 | 0.00172348 | +33.84% | — | Insufficient data |
| mode_weight_tv | 1/1 | 1 | 0.0690323 | 0.125901 | -0.0568691 | -45.17% | — | Insufficient data |

#### MCMC mixing and effective sample size

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ess_bulk_min | 1/1 | 1 | 159.116 | 139.364 | 19.7517 | +14.17% | — | Insufficient data |
| ess_bulk_median | 1/1 | 1 | 165.652 | 154.216 | 11.4365 | +7.42% | — | Insufficient data |
| ess_tail_min | 1/1 | 1 | 331.688 | 334.908 | -3.2209 | -0.96% | — | Insufficient data |
| ess_log_density | 1/1 | 1 | 579.855 | 466.124 | 113.732 | +24.40% | — | Insufficient data |
| ess_log_density_tail | 1/1 | 1 | 335.988 | 597.466 | -261.478 | -43.76% | — | Insufficient data |
| ess_mode_min | 1/1 | 1 | 84.6176 | 45.2453 | 39.3723 | +87.02% | — | Insufficient data |
| ess_mode_tail_min | 1/1 | 1 | 84.6176 | 45.2453 | 39.3723 | +87.02% | — | Insufficient data |
| bulk_ess | 1/1 | 1 | 128.419 | 79.7759 | 48.6432 | +60.97% | — | Insufficient data |
| tail_ess | 1/1 | 1 | 142.645 | 63.3716 | 79.273 | +125.09% | — | Insufficient data |
| rhat | 1/1 | 1 | 1.1239 | 1.15988 | -0.0359799 | — | — | Insufficient data |
| mode_switching_rate | 1/1 | 1 | 0.344246 | 0.311508 | 0.0327381 | +10.51% | — | Insufficient data |
| local_mode_switching_rate | 1/1 | 1 | 0.0525794 | 0.0541667 | -0.0015873 | -2.93% | — | Insufficient data |
| global_mode_switching_rate | 1/1 | 1 | 0.270833 | 0.233135 | 0.0376984 | +16.17% | — | Insufficient data |
| mode_switches | 1/1 | 1 | 347 | 314 | 33 | +10.51% | — | Insufficient data |
| global_acceptance | 1/1 | 1 | 0.311523 | 0.276367 | 0.0351562 | +12.72% | — | Insufficient data |

#### Computational sampling efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ess_per_sampling_second | 1/1 | 1 | 8.02698 | 6.18848 | 1.8385 | +29.71% | — | Insufficient data |
| ess_per_total_second | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| mode_ess_per_sampling_second | 1/1 | 1 | 4.26874 | 2.00912 | 2.25962 | +112.47% | — | Insufficient data |
| mode_ess_per_total_second | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |

#### ODE integration efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ode_steps_mean | 1/1 | 1 | 41.0133 | 50.3617 | -9.34831 | -18.56% | — | Insufficient data |
| ode_steps_median | 1/1 | 1 | 40 | 49 | -9 | -18.37% | — | Insufficient data |
| ode_steps_total | 1/1 | 1 | 125993 | 154711 | -28718 | -18.56% | — | Insufficient data |
| nfe_mean | 1/1 | 1 | 248.08 | 304.17 | -56.0898 | -18.44% | — | Insufficient data |
| nfe_median | 1/1 | 1 | 242 | 296 | -54 | -18.24% | — | Insufficient data |
| nfe_total | 1/1 | 1 | 762102 | 934410 | -172308 | -18.44% | — | Insufficient data |

#### Runtime breakdown

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| training_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| wall_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| assignment_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| frozen_setup_seconds | 1/1 | 1 | 0.995588 | 1.01789 | -0.0223042 | -2.19% | — | Insufficient data |
| frozen_compile_seconds | 1/1 | 1 | 3.20671 | 3.23252 | -0.0258023 | -0.80% | — | Insufficient data |
| frozen_burnin_seconds | 1/1 | 1 | 10.3998 | 11.8049 | -1.40511 | -11.90% | — | Insufficient data |
| frozen_sampling_seconds | 1/1 | 1 | 19.8226 | 22.5199 | -2.69731 | -11.98% | — | Insufficient data |
| end_to_end_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |

### OT versus ORIGINAL (1 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **mmd** | 1/1 | 1 | 0.0142031 | 0.0209188 | -0.00671565 | -32.10% | — | Insufficient data |
| ksd_u | 1/1 | 1 | 0.00644005 | 0.00353016 | 0.00290989 | +82.43% | — | Insufficient data |
| ksd_v | 1/1 | 1 | 0.00681625 | 0.00387188 | 0.00294437 | +76.05% | — | Insufficient data |
| mode_weight_tv | 1/1 | 1 | 0.0690323 | 0.112174 | -0.043142 | -38.46% | — | Insufficient data |

#### MCMC mixing and effective sample size

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ess_bulk_min | 1/1 | 1 | 159.116 | 80.6817 | 78.4341 | +97.21% | — | Insufficient data |
| ess_bulk_median | 1/1 | 1 | 165.652 | 129.306 | 36.3461 | +28.11% | — | Insufficient data |
| ess_tail_min | 1/1 | 1 | 331.688 | 276.372 | 55.3153 | +20.01% | — | Insufficient data |
| ess_log_density | 1/1 | 1 | 579.855 | 537.917 | 41.9387 | +7.80% | — | Insufficient data |
| ess_log_density_tail | 1/1 | 1 | 335.988 | 496.541 | -160.553 | -32.33% | — | Insufficient data |
| ess_mode_min | 1/1 | 1 | 84.6176 | 31.6605 | 52.9571 | +167.27% | — | Insufficient data |
| ess_mode_tail_min | 1/1 | 1 | 84.6176 | 31.6605 | 52.9571 | +167.27% | — | Insufficient data |
| bulk_ess | 1/1 | 1 | 128.419 | 50.6728 | 77.7463 | +153.43% | — | Insufficient data |
| tail_ess | 1/1 | 1 | 142.645 | 70.3525 | 72.2921 | +102.76% | — | Insufficient data |
| rhat | 1/1 | 1 | 1.1239 | 1.25808 | -0.134181 | — | — | Insufficient data |
| mode_switching_rate | 1/1 | 1 | 0.344246 | 0.333333 | 0.0109127 | +3.27% | — | Insufficient data |
| local_mode_switching_rate | 1/1 | 1 | 0.0525794 | 0.0501984 | 0.00238095 | +4.74% | — | Insufficient data |
| global_mode_switching_rate | 1/1 | 1 | 0.270833 | 0.243056 | 0.0277778 | +11.43% | — | Insufficient data |
| mode_switches | 1/1 | 1 | 347 | 336 | 11 | +3.27% | — | Insufficient data |
| global_acceptance | 1/1 | 1 | 0.311523 | 0.287109 | 0.0244141 | +8.50% | — | Insufficient data |

#### Computational sampling efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ess_per_sampling_second | 1/1 | 1 | 8.02698 | 3.67468 | 4.35229 | +118.44% | — | Insufficient data |
| ess_per_total_second | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| mode_ess_per_sampling_second | 1/1 | 1 | 4.26874 | 1.44199 | 2.82675 | +196.03% | — | Insufficient data |
| mode_ess_per_total_second | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |

#### ODE integration efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ode_steps_mean | 1/1 | 1 | 41.0133 | 49.5618 | -8.5485 | -17.25% | — | Insufficient data |
| ode_steps_median | 1/1 | 1 | 40 | 49 | -9 | -18.37% | — | Insufficient data |
| ode_steps_total | 1/1 | 1 | 125993 | 152254 | -26261 | -17.25% | — | Insufficient data |
| nfe_mean | 1/1 | 1 | 248.08 | 299.371 | -51.291 | -17.13% | — | Insufficient data |
| nfe_median | 1/1 | 1 | 242 | 296 | -54 | -18.24% | — | Insufficient data |
| nfe_total | 1/1 | 1 | 762102 | 919668 | -157566 | -17.13% | — | Insufficient data |

#### Runtime breakdown

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| training_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| wall_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| frozen_setup_seconds | 1/1 | 1 | 0.995588 | 1.00168 | -0.006088 | -0.61% | — | Insufficient data |
| frozen_compile_seconds | 1/1 | 1 | 3.20671 | 3.19308 | 0.013638 | +0.43% | — | Insufficient data |
| frozen_burnin_seconds | 1/1 | 1 | 10.3998 | 11.251 | -0.851214 | -7.57% | — | Insufficient data |
| frozen_sampling_seconds | 1/1 | 1 | 19.8226 | 21.9561 | -2.13346 | -9.72% | — | Insufficient data |
| end_to_end_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
