# Paired OT-MFM comparison

Differences are OT minus reference. Each metric uses the same finite seed pairs for both means and their difference. Two-sided paired t intervals use at least two pairs. Runtime and ESS per second use exclusive-run pairs with matching timing scopes. Assessments apply to individual intervals without multiplicity adjustment.

## 4-mode (4-mode-k10)

Available runs include 1 original, 1 iid, 1 ot.

### OT versus ORIGINAL (1 common seeds)

| Metric | Pairs | OT mean | Reference mean | Difference | 95% paired interval | Assessment |
|---|---:|---:|---:|---:|---:|---|
| **mmd** | 1/1 | 0.00214758 | 0.00181154 | 0.000336043 | — | Insufficient data |
| ksd_u | 1/1 | 0.00712137 | 0.00516057 | 0.00196081 | — | Insufficient data |
| ksd_v | 1/1 | 0.00747696 | 0.00550866 | 0.0019683 | — | Insufficient data |
| training_seconds | 0/1 | — | — | — | — | Different timing scopes |
| wall_seconds | 0/1 | — | — | — | — | Different timing scopes |

### OT versus IID (1 common seeds)

| Metric | Pairs | OT mean | Reference mean | Difference | 95% paired interval | Assessment |
|---|---:|---:|---:|---:|---:|---|
| **mmd** | 1/1 | 0.00214758 | 0.00167923 | 0.000468358 | — | Insufficient data |
| ksd_u | 1/1 | 0.00712137 | 0.00622843 | 0.000892945 | — | Insufficient data |
| ksd_v | 1/1 | 0.00747696 | 0.00657441 | 0.000902551 | — | Insufficient data |
| training_seconds | 1/1 | 506.074 | 612.204 | -106.13 | — | Insufficient data |
| wall_seconds | 1/1 | 565.959 | 692.29 | -126.33 | — | Insufficient data |
| assignment_seconds | 1/1 | 10.7684 | 0 | 10.7684 | — | Insufficient data |
| global_acceptance | 1/1 | 0.316492 | 0.309437 | 0.00705534 | — | Insufficient data |

## 4-mode (4-mode-k5000)

Available runs include 1 original, 1 iid, 1 ot.

### OT versus ORIGINAL (1 common seeds)

| Metric | Pairs | OT mean | Reference mean | Difference | 95% paired interval | Assessment |
|---|---:|---:|---:|---:|---:|---|
| **mmd** | 1/1 | 0.00398691 | 0.00438276 | -0.000395852 | — | Insufficient data |
| ksd_u | 1/1 | 0.00888793 | 0.00913073 | -0.0002428 | — | Insufficient data |
| ksd_v | 1/1 | 0.00925374 | 0.0094907 | -0.000236954 | — | Insufficient data |
| training_seconds | 0/1 | — | — | — | — | Different timing scopes |
| wall_seconds | 0/1 | — | — | — | — | Different timing scopes |

### OT versus IID (1 common seeds)

| Metric | Pairs | OT mean | Reference mean | Difference | 95% paired interval | Assessment |
|---|---:|---:|---:|---:|---:|---|
| **mmd** | 1/1 | 0.00398691 | 0.00393717 | 4.97397e-05 | — | Insufficient data |
| ksd_u | 1/1 | 0.00888793 | 0.00589966 | 0.00298827 | — | Insufficient data |
| ksd_v | 1/1 | 0.00925374 | 0.00623981 | 0.00301393 | — | Insufficient data |
| training_seconds | 1/1 | 24.1462 | 14.5574 | 9.58873 | — | Insufficient data |
| wall_seconds | 1/1 | 114.829 | 106.48 | 8.34932 | — | Insufficient data |
| assignment_seconds | 1/1 | 10.501 | 0 | 10.501 | — | Insufficient data |

## gaussian-mixture (16-mode-k10)

Available runs include 1 original, 1 iid, 1 ot.

### OT versus ORIGINAL (1 common seeds)

| Metric | Pairs | OT mean | Reference mean | Difference | 95% paired interval | Assessment |
|---|---:|---:|---:|---:|---:|---|
| **mmd** | 1/1 | 0.00346549 | 0.00333356 | 0.000131925 | — | Insufficient data |
| ksd_u | 1/1 | 0.0115645 | 0.00539711 | 0.00616736 | — | Insufficient data |
| ksd_v | 1/1 | 0.0119709 | 0.00577884 | 0.00619206 | — | Insufficient data |
| training_seconds | 0/1 | — | — | — | — | Different timing scopes |
| wall_seconds | 0/1 | — | — | — | — | Different timing scopes |

### OT versus IID (1 common seeds)

| Metric | Pairs | OT mean | Reference mean | Difference | 95% paired interval | Assessment |
|---|---:|---:|---:|---:|---:|---|
| **mmd** | 1/1 | 0.00346549 | 0.00315305 | 0.000312435 | — | Insufficient data |
| ksd_u | 1/1 | 0.0115645 | 0.00583814 | 0.00572633 | — | Insufficient data |
| ksd_v | 1/1 | 0.0119709 | 0.00622765 | 0.00574326 | — | Insufficient data |
| training_seconds | 1/1 | 746.343 | 852.218 | -105.875 | — | Insufficient data |
| wall_seconds | 1/1 | 838.081 | 969.856 | -131.775 | — | Insufficient data |
| assignment_seconds | 1/1 | 11.8962 | 0 | 11.8962 | — | Insufficient data |
| global_acceptance | 1/1 | 0.28464 | 0.272009 | 0.0126308 | — | Insufficient data |

## gaussian-mixture (16-mode-k5000)

Available runs include 1 original, 1 iid, 1 ot.

### OT versus ORIGINAL (1 common seeds)

| Metric | Pairs | OT mean | Reference mean | Difference | 95% paired interval | Assessment |
|---|---:|---:|---:|---:|---:|---|
| **mmd** | 1/1 | 0.0142031 | 0.0209188 | -0.00671565 | — | Insufficient data |
| ksd_u | 1/1 | 0.00644005 | 0.00353016 | 0.00290989 | — | Insufficient data |
| ksd_v | 1/1 | 0.00681625 | 0.00387188 | 0.00294437 | — | Insufficient data |
| training_seconds | 0/1 | — | — | — | — | Different timing scopes |
| wall_seconds | 0/1 | — | — | — | — | Different timing scopes |

### OT versus IID (1 common seeds)

| Metric | Pairs | OT mean | Reference mean | Difference | 95% paired interval | Assessment |
|---|---:|---:|---:|---:|---:|---|
| **mmd** | 1/1 | 0.0142031 | 0.0158221 | -0.00161895 | — | Insufficient data |
| ksd_u | 1/1 | 0.00644005 | 0.00474013 | 0.00169992 | — | Insufficient data |
| ksd_v | 1/1 | 0.00681625 | 0.00509277 | 0.00172348 | — | Insufficient data |
| training_seconds | 1/1 | 24.5987 | 14.6151 | 9.98359 | — | Insufficient data |
| wall_seconds | 1/1 | 106.2 | 118.809 | -12.6098 | — | Insufficient data |
| assignment_seconds | 1/1 | 11.741 | 0 | 11.741 | — | Insufficient data |
