# Paired OT-MFM comparison

Differences are OT minus reference. Each metric uses the same finite seed pairs for both means and their difference. OT versus IID is the primary comparison for the effect of OT pairing. Two-sided paired t intervals use at least two pairs. Relative differences use positive reference means and comparable nonnegative values. Runtime and ESS per second use verified exclusive-run pairs with matching per-metric timing scopes, environments, and budgets. Historical raw timings are retained in the run records. Frozen-chain comparisons require matching sampling protocols when available. Actual ODE work also requires matching solver settings. Mode ESS uses posterior component responsibilities in new records. Historical extended records use MAP mode indicators. Read mode switching together with ESS and mode weight accuracy. Assessments apply to individual intervals without multiplicity adjustment.

## 4-mode (4-mode-k5000 | frozen-v2 n4 b2 d8 q5)

Available runs include 1 original, 1 iid, 1 ot.

### OT versus IID (1 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **mmd** | 1/1 | 1 | 0.950561 | 0.934853 | 0.0157072 | +1.68% | — | Insufficient data |
| ksd_u | 1/1 | 1 | 2.48861 | 2.56863 | -0.0800262 | -3.12% | — | Insufficient data |
| ksd_v | 1/1 | 1 | 2.58243 | 2.6714 | -0.0889713 | -3.33% | — | Insufficient data |
| mode_weight_tv | 1/1 | 1 | 0.5 | 0.5 | 0 | +0.00% | — | Insufficient data |

#### MCMC mixing and effective sample size

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ess_bulk_min | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| ess_bulk_median | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| ess_tail_min | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| ess_log_density | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| ess_log_density_tail | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| ess_mode_min | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| ess_mode_tail_min | 1/1 | 1 | 32 | 32 | 0 | +0.00% | — | Insufficient data |
| ess_mode_responsibility_min | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| bulk_ess | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| tail_ess | 1/1 | 1 | 32 | 32 | 0 | +0.00% | — | Insufficient data |
| rhat | 1/1 | 1 | 5.27428 | 5.27428 | 0 | — | — | Insufficient data |
| mode_switching_rate | 1/1 | 1 | 0 | 0 | 0 | — | — | Insufficient data |
| local_mode_switching_rate | 1/1 | 1 | 0 | 0 | 0 | — | — | Insufficient data |
| global_mode_switching_rate | 1/1 | 1 | 0 | 0 | 0 | — | — | Insufficient data |
| mode_switches | 1/1 | 1 | 0 | 0 | 0 | — | — | Insufficient data |
| global_acceptance | 1/1 | 1 | 0.3125 | 0.3125 | 0 | +0.00% | — | Insufficient data |

#### Computational sampling efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ess_per_sampling_second | 1/1 | 1 | 241.689 | 214.806 | 26.8824 | +12.51% | — | Insufficient data |
| ess_per_total_second | 1/1 | 1 | 7.49914 | 7.4614 | 0.0377413 | +0.51% | — | Insufficient data |
| mode_ess_per_sampling_second | 1/1 | 1 | 241.689 | 214.806 | 26.8824 | +12.51% | — | Insufficient data |
| mode_ess_per_total_second | 1/1 | 1 | 7.49914 | 7.4614 | 0.0377413 | +0.51% | — | Insufficient data |

#### ODE integration efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ode_steps_mean | 1/1 | 1 | 8.2125 | 8.2875 | -0.075 | -0.90% | — | Insufficient data |
| ode_steps_median | 1/1 | 1 | 8 | 8 | 0 | +0.00% | — | Insufficient data |
| ode_steps_total | 1/1 | 1 | 657 | 663 | -6 | -0.90% | — | Insufficient data |
| nfe_mean | 1/1 | 1 | 51.275 | 51.725 | -0.45 | -0.87% | — | Insufficient data |
| nfe_median | 1/1 | 1 | 50 | 50 | 0 | +0.00% | — | Insufficient data |
| nfe_total | 1/1 | 1 | 4102 | 4138 | -36 | -0.87% | — | Insufficient data |

#### Runtime breakdown

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| training_seconds | 1/1 | 1 | 2.22693 | 2.13153 | 0.0954038 | +4.48% | — | Insufficient data |
| wall_seconds | 1/1 | 1 | 5.92731 | 5.86177 | 0.0655409 | +1.12% | — | Insufficient data |
| assignment_seconds | 1/1 | 1 | 0.162932 | 0 | 0.162932 | — | — | Insufficient data |
| frozen_setup_seconds | 1/1 | 1 | 0.99008 | 1.00434 | -0.0142615 | -1.42% | — | Insufficient data |
| frozen_compile_seconds | 1/1 | 1 | 2.95354 | 3.05089 | -0.0973533 | -3.19% | — | Insufficient data |
| frozen_burnin_seconds | 1/1 | 1 | 0.0528815 | 0.044218 | 0.0086635 | +19.59% | — | Insufficient data |
| frozen_sampling_seconds | 1/1 | 1 | 0.199285 | 0.224224 | -0.0249399 | -11.12% | — | Insufficient data |
| end_to_end_seconds | 1/1 | 1 | 6.42271 | 6.4552 | -0.0324875 | -0.50% | — | Insufficient data |

### OT versus ORIGINAL (1 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **mmd** | 1/1 | 1 | 0.950561 | 0.240013 | 0.710547 | +296.05% | — | Insufficient data |
| ksd_u | 1/1 | 1 | 2.48861 | 9.91105 | -7.42245 | -74.89% | — | Insufficient data |
| ksd_v | 1/1 | 1 | 2.58243 | 10.3649 | -7.78248 | -75.08% | — | Insufficient data |
| mode_weight_tv | 1/1 | 1 | 0.5 | 0.5 | 0 | +0.00% | — | Insufficient data |

#### MCMC mixing and effective sample size

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ess_bulk_min | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| ess_bulk_median | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| ess_tail_min | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| ess_log_density | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| ess_log_density_tail | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| ess_mode_min | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| ess_mode_responsibility_min | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| bulk_ess | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| rhat | 1/1 | 1 | 5.27428 | 8.67275 | -3.39847 | — | — | Insufficient data |
| mode_switching_rate | 1/1 | 1 | 0 | 0 | 0 | — | — | Insufficient data |
| local_mode_switching_rate | 1/1 | 1 | 0 | 0 | 0 | — | — | Insufficient data |
| global_mode_switching_rate | 1/1 | 1 | 0 | 0 | 0 | — | — | Insufficient data |
| mode_switches | 1/1 | 1 | 0 | 0 | 0 | — | — | Insufficient data |
| global_acceptance | 1/1 | 1 | 0.3125 | 0.375 | -0.0625 | -16.67% | — | Insufficient data |

#### Computational sampling efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ess_per_sampling_second | 1/1 | 1 | 241.689 | 227.759 | 13.9298 | +6.12% | — | Insufficient data |
| ess_per_total_second | 0/1 | — | — | — | — | — | — | Different timing scopes |
| mode_ess_per_sampling_second | 1/1 | 1 | 241.689 | 227.759 | 13.9298 | +6.12% | — | Insufficient data |
| mode_ess_per_total_second | 0/1 | — | — | — | — | — | — | Different timing scopes |

#### ODE integration efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ode_steps_mean | 1/1 | 1 | 8.2125 | 8.775 | -0.5625 | -6.41% | — | Insufficient data |
| ode_steps_median | 1/1 | 1 | 8 | 8 | 0 | +0.00% | — | Insufficient data |
| ode_steps_total | 1/1 | 1 | 657 | 702 | -45 | -6.41% | — | Insufficient data |
| nfe_mean | 1/1 | 1 | 51.275 | 54.65 | -3.375 | -6.18% | — | Insufficient data |
| nfe_median | 1/1 | 1 | 50 | 50 | 0 | +0.00% | — | Insufficient data |
| nfe_total | 1/1 | 1 | 4102 | 4372 | -270 | -6.18% | — | Insufficient data |

#### Runtime breakdown

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| training_seconds | 0/1 | — | — | — | — | — | — | Different timing scopes |
| wall_seconds | 0/1 | — | — | — | — | — | — | Different timing scopes |
| frozen_setup_seconds | 1/1 | 1 | 0.99008 | 1.01601 | -0.025931 | -2.55% | — | Insufficient data |
| frozen_compile_seconds | 1/1 | 1 | 2.95354 | 3.03033 | -0.0767891 | -2.53% | — | Insufficient data |
| frozen_burnin_seconds | 1/1 | 1 | 0.0528815 | 0.0508431 | 0.00203842 | +4.01% | — | Insufficient data |
| frozen_sampling_seconds | 1/1 | 1 | 0.199285 | 0.211473 | -0.0121883 | -5.76% | — | Insufficient data |
| end_to_end_seconds | 0/1 | — | — | — | — | — | — | Different timing scopes |
