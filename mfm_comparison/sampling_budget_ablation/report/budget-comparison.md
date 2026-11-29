# Gaussian frozen sampling-budget ablation

Each pair uses the same target, trained checkpoint, seed, and underlying trajectory. The burn-in and retained slices change across tiers. Frozen discrepancy metrics compare the same number of retained states per chain, and MMD uses a fixed exact-mixture reference for each target and seed. The squared MMD and KSD U estimators can yield signed values, and both are descriptive for autocorrelated draws.

Differences are the larger tier minus current. The table reports the seed-paired mean differences and two-sided 95% t intervals, which require at least two usable pairs. Relative changes use positive comparable means and are omitted for the signed discrepancy estimators and R-hat. The tables describe finite-budget sensitivity on these checkpoints. Testing numerical solver bias requires varying the solver settings under a fixed sampling budget. ESS uses the full retained budget and can increase with the number of retained draws.

| Tier | Burn-in cycles | Retained cycles | Records |
|---|---:|---:|---:|
| current | 64 | 256 | — |
| short | 256 | 1024 | 120 |
| medium | 500 | 2000 | — |
| long | 1000 | 5000 | — |

Current records have yet to be collected. For seed-paired method comparisons within the available budgets, see the corresponding tier reports.

- [Short paired report](short/comparison.md)
