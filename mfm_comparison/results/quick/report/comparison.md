# Paired OT-MFM comparison

Differences are OT minus reference. Each metric uses the same finite seed pairs for both means and their difference. Two-sided paired t intervals use at least two pairs. Runtime and ESS per second use pairs with matching timing scopes. Assessments apply to individual intervals without multiplicity adjustment.

## 4-mode (4-mode-k10)

Available runs include 1 original, 1 iid, 1 ot.

### OT versus ORIGINAL (1 common seeds)

| Metric | Pairs | OT mean | Reference mean | Difference | 95% paired interval | Assessment |
|---|---:|---:|---:|---:|---:|---|
| **mmd** | 1/1 | 0.950308 | 0.240033 | 0.710275 | — | Insufficient data |
| ksd_u | 1/1 | 2.48918 | 9.91293 | -7.42375 | — | Insufficient data |
| ksd_v | 1/1 | 2.58314 | 10.3669 | -7.78371 | — | Insufficient data |
| training_seconds | 0/1 | — | — | — | — | Different timing scopes |
| wall_seconds | 0/1 | — | — | — | — | Different timing scopes |

### OT versus IID (1 common seeds)

| Metric | Pairs | OT mean | Reference mean | Difference | 95% paired interval | Assessment |
|---|---:|---:|---:|---:|---:|---|
| **mmd** | 1/1 | 0.950308 | 0.934532 | 0.0157753 | — | Insufficient data |
| ksd_u | 1/1 | 2.48918 | 2.56966 | -0.0804843 | — | Insufficient data |
| ksd_v | 1/1 | 2.58314 | 2.67259 | -0.08945 | — | Insufficient data |
| training_seconds | 1/1 | 2.98107 | 2.84466 | 0.136414 | — | Insufficient data |
| wall_seconds | 1/1 | 6.85253 | 6.67146 | 0.181069 | — | Insufficient data |
| assignment_seconds | 1/1 | 0.170336 | 0 | 0.170336 | — | Insufficient data |
| global_acceptance | 1/1 | 0.773438 | 0.78125 | -0.0078125 | — | Insufficient data |
