# Paired OT-MFM comparison

Differences are OT minus reference. Each metric uses the same finite seed pairs for both means and their difference. OT versus IID is the primary comparison for the effect of OT pairing. Two-sided paired t intervals use at least two pairs. Relative differences use positive reference means and comparable nonnegative values. Runtime and ESS per second use verified exclusive-run pairs with matching per-metric timing scopes, environments, and budgets. Historical raw timings are retained in the run records. Frozen-chain comparisons require matching sampling protocols when available. Actual ODE work also requires matching solver settings. Mode ESS uses posterior component responsibilities in new records. Historical extended records use MAP mode indicators. Read mode switching together with ESS and mode weight accuracy. Assessments apply to individual intervals without multiplicity adjustment.

## 4-mode (4-mode-k5000)

Available runs include 1 original, 1 iid, 1 ot.

### OT versus IID (1 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **mmd** | 1/1 | 1 | 0.950561 | 0.934853 | 0.0157072 | +1.68% | — | Insufficient data |
| ksd_u | 1/1 | 1 | 2.48861 | 2.56863 | -0.0800262 | -3.12% | — | Insufficient data |
| ksd_v | 1/1 | 1 | 2.58243 | 2.6714 | -0.0889713 | -3.33% | — | Insufficient data |

#### MCMC mixing and effective sample size

No paired measurements available.

#### Computational sampling efficiency

No paired measurements available.

#### ODE integration efficiency

No paired measurements available.

#### Runtime breakdown

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| training_seconds | 1/1 | 1 | 2.22693 | 2.13153 | 0.0954038 | +4.48% | — | Insufficient data |
| wall_seconds | 1/1 | 1 | 5.92731 | 5.86177 | 0.0655409 | +1.12% | — | Insufficient data |
| assignment_seconds | 1/1 | 1 | 0.162932 | 0 | 0.162932 | — | — | Insufficient data |

### OT versus ORIGINAL (1 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **mmd** | 1/1 | 1 | 0.950561 | 0.240013 | 0.710547 | +296.05% | — | Insufficient data |
| ksd_u | 1/1 | 1 | 2.48861 | 9.91105 | -7.42245 | -74.89% | — | Insufficient data |
| ksd_v | 1/1 | 1 | 2.58243 | 10.3649 | -7.78248 | -75.08% | — | Insufficient data |

#### MCMC mixing and effective sample size

No paired measurements available.

#### Computational sampling efficiency

No paired measurements available.

#### ODE integration efficiency

No paired measurements available.

#### Runtime breakdown

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| training_seconds | 0/1 | — | — | — | — | — | — | Different timing scopes |
| wall_seconds | 0/1 | — | — | — | — | — | — | Different timing scopes |
