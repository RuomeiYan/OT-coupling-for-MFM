# Paired OT-MFM comparison

Differences are OT minus reference. Each metric uses the same finite seed pairs for both means and their difference. OT versus IID is the primary comparison for the effect of OT pairing. Two-sided paired t intervals use at least two pairs. Relative differences use positive reference means and comparable nonnegative values. Runtime and ESS per second use verified exclusive-run pairs with matching per-metric timing scopes, environments, and budgets. Historical raw timings are retained in the run records. Frozen-chain comparisons require matching sampling protocols when available. Actual ODE work also requires matching solver settings. Mode ESS uses posterior component responsibilities in new records. Historical extended records use MAP mode indicators. Read mode switching together with ESS and mode weight accuracy. Assessments apply to individual intervals without multiplicity adjustment.

## 4-mode (4-mode-k10)

Available runs include 10 original, 10 iid, 10 ot.

### OT versus IID (10 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **mmd** | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 0.00258539 | 0.00190892 | 0.000676474 | +35.44% | [0.000348911, 0.00100404] | OT worse |
| ksd_u | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 0.0108694 | 0.00614323 | 0.00472621 | +76.93% | [0.00169143, 0.00776099] | OT worse |
| ksd_v | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 0.0112202 | 0.00648395 | 0.00473628 | +73.05% | [0.00170279, 0.00776978] | OT worse |

#### MCMC mixing and effective sample size

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| global_acceptance | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 0.316109 | 0.305627 | 0.0104815 | +3.43% | [0.00833557, 0.0126274] | OT improved |

#### Computational sampling efficiency

No paired measurements available.

#### ODE integration efficiency

No paired measurements available.

#### Runtime breakdown

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| training_seconds | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 501.819 | 616.761 | -114.942 | -18.64% | [-132.94, -96.9443] | OT improved |
| wall_seconds | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 564.131 | 706.45 | -142.319 | -20.15% | [-163.557, -121.081] | OT improved |
| assignment_seconds | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 10.3111 | 0 | 10.3111 | — | [10.226, 10.3963] | Descriptive |

### OT versus ORIGINAL (10 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **mmd** | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 0.00258539 | 0.00209598 | 0.00048941 | +23.35% | [-0.000251649, 0.00123047] | Inconclusive |
| ksd_u | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 0.0108694 | 0.00615899 | 0.00471045 | +76.48% | [0.000879149, 0.00854175] | OT worse |
| ksd_v | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 0.0112202 | 0.0065059 | 0.00471433 | +72.46% | [0.000879953, 0.00854871] | OT worse |

#### MCMC mixing and effective sample size

No paired measurements available.

#### Computational sampling efficiency

No paired measurements available.

#### ODE integration efficiency

No paired measurements available.

#### Runtime breakdown

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| training_seconds | 0/10 | — | — | — | — | — | — | Different timing scopes |
| wall_seconds | 0/10 | — | — | — | — | — | — | Different timing scopes |

## 4-mode (4-mode-k5000)

Available runs include 10 original, 10 iid, 10 ot.

### OT versus IID (10 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **mmd** | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 0.00394372 | 0.00408788 | -0.000144158 | -3.53% | [-0.000795435, 0.000507119] | Inconclusive |
| ksd_u | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 0.0119986 | 0.00616318 | 0.00583537 | +94.68% | [0.000929611, 0.0107411] | OT worse |
| ksd_v | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 0.0123611 | 0.00650464 | 0.00585649 | +90.04% | [0.000944825, 0.0107682] | OT worse |

#### MCMC mixing and effective sample size

No paired measurements available.

#### Computational sampling efficiency

No paired measurements available.

#### ODE integration efficiency

No paired measurements available.

#### Runtime breakdown

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| training_seconds | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 23.3797 | 13.9236 | 9.45608 | +67.91% | [8.97427, 9.93789] | OT worse |
| wall_seconds | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 102.259 | 102.585 | -0.326425 | -0.32% | [-10.2683, 9.61545] | Inconclusive |
| assignment_seconds | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 10.124 | 0 | 10.124 | — | [10.0494, 10.1985] | Descriptive |

### OT versus ORIGINAL (10 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **mmd** | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 0.00394372 | 0.00432857 | -0.000384847 | -8.89% | [-0.00196018, 0.00119049] | Inconclusive |
| ksd_u | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 0.0119986 | 0.00700997 | 0.00498858 | +71.16% | [0.000588028, 0.00938913] | OT worse |
| ksd_v | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 0.0123611 | 0.00735929 | 0.00500184 | +67.97% | [0.000597629, 0.00940606] | OT worse |

#### MCMC mixing and effective sample size

No paired measurements available.

#### Computational sampling efficiency

No paired measurements available.

#### ODE integration efficiency

No paired measurements available.

#### Runtime breakdown

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| training_seconds | 0/10 | — | — | — | — | — | — | Different timing scopes |
| wall_seconds | 0/10 | — | — | — | — | — | — | Different timing scopes |

## gaussian-mixture (16-mode-k10)

Available runs include 10 original, 10 iid, 10 ot.

### OT versus IID (10 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **mmd** | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 0.0037883 | 0.0034339 | 0.000354402 | +10.32% | [-0.000132105, 0.000840909] | Inconclusive |
| ksd_u | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 0.0108879 | 0.00662141 | 0.00426651 | +64.44% | [0.00207057, 0.00646246] | OT worse |
| ksd_v | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 0.0112974 | 0.00701053 | 0.00428688 | +61.15% | [0.00209283, 0.00648094] | OT worse |

#### MCMC mixing and effective sample size

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| global_acceptance | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 0.278738 | 0.272914 | 0.00582324 | +2.13% | [0.00266262, 0.00898386] | OT improved |

#### Computational sampling efficiency

No paired measurements available.

#### ODE integration efficiency

No paired measurements available.

#### Runtime breakdown

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| training_seconds | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 716.731 | 881.813 | -165.082 | -18.72% | [-203.982, -126.182] | OT improved |
| wall_seconds | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 809.044 | 1017.78 | -208.735 | -20.51% | [-252.423, -165.048] | OT improved |
| assignment_seconds | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 11.776 | 0 | 11.776 | — | [11.6332, 11.9188] | Descriptive |

### OT versus ORIGINAL (10 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **mmd** | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 0.0037883 | 0.0036556 | 0.000132697 | +3.63% | [-0.000491032, 0.000756425] | Inconclusive |
| ksd_u | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 0.0108879 | 0.0071668 | 0.00372112 | +51.92% | [0.0014528, 0.00598944] | OT worse |
| ksd_v | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 0.0112974 | 0.00756481 | 0.00373261 | +49.34% | [0.00146314, 0.00600207] | OT worse |

#### MCMC mixing and effective sample size

No paired measurements available.

#### Computational sampling efficiency

No paired measurements available.

#### ODE integration efficiency

No paired measurements available.

#### Runtime breakdown

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| training_seconds | 0/10 | — | — | — | — | — | — | Different timing scopes |
| wall_seconds | 0/10 | — | — | — | — | — | — | Different timing scopes |

## gaussian-mixture (16-mode-k5000)

Available runs include 10 original, 10 iid, 10 ot.

### OT versus IID (10 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **mmd** | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 0.0173972 | 0.0180523 | -0.000655123 | -3.63% | [-0.00111457, -0.000195675] | OT improved |
| ksd_u | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 0.00512405 | 0.00404704 | 0.00107701 | +26.61% | [0.000556318, 0.0015977] | OT worse |
| ksd_v | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 0.0054959 | 0.00439769 | 0.00109821 | +24.97% | [0.000570924, 0.0016255] | OT worse |

#### MCMC mixing and effective sample size

No paired measurements available.

#### Computational sampling efficiency

No paired measurements available.

#### ODE integration efficiency

No paired measurements available.

#### Runtime breakdown

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| training_seconds | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 25.1352 | 13.6034 | 11.5319 | +84.77% | [11.3157, 11.748] | OT worse |
| wall_seconds | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 114.515 | 120.305 | -5.78975 | -4.81% | [-12.3959, 0.81641] | Inconclusive |
| assignment_seconds | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 11.9468 | 0 | 11.9468 | — | [11.8449, 12.0487] | Descriptive |

### OT versus ORIGINAL (10 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **mmd** | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 0.0173972 | 0.0195283 | -0.00213109 | -10.91% | [-0.00449055, 0.000228378] | Inconclusive |
| ksd_u | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 0.00512405 | 0.00370719 | 0.00141686 | +38.22% | [0.000587214, 0.00224651] | OT worse |
| ksd_v | 10/10 | 0, 1, 1024, 59049, 1048576, 9765625, 60466176, 282475249, 1073741824, 3486784401 | 0.0054959 | 0.0040558 | 0.0014401 | +35.51% | [0.000607424, 0.00227277] | OT worse |

#### MCMC mixing and effective sample size

No paired measurements available.

#### Computational sampling efficiency

No paired measurements available.

#### ODE integration efficiency

No paired measurements available.

#### Runtime breakdown

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| training_seconds | 0/10 | — | — | — | — | — | — | Different timing scopes |
| wall_seconds | 0/10 | — | — | — | — | — | — | Different timing scopes |
