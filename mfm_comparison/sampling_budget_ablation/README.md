# Short sampling-budget ablation

The Short study completed all 120 checkpoint evaluations on November 28, 2026. The four Gaussian configurations each use 10 matched seeds and three methods. The [Short paired report](report/short/comparison.md) reports comparisons within this budget.

This study reuses the 120 trained Gaussian-mixture checkpoints from the completed MFM study. Each checkpoint is run at a fixed target with 16 chains, matched starting states and keys, and five local MALA proposals followed by one global flow proposal per cycle. The solver and trained parameters are held fixed.

| Output folder | Burn-in | Retained cycles per chain |
| --- | ---: | ---: |
| `current/` | 64 | 256 |
| `short/` | 256 | 1,024 |
| `medium/` | 500 | 2,000 |
| `long/` | 1,000 | 5,000 |

Each tier takes its specified window from a single shared trajectory. The study uses 256 evenly spaced retained states per chain and a matched independent target sample to evaluate frozen-chain MMD and KSD on the same sample size at every tier. Rank-normalized split R̂ and mode responsibility ESS use all retained states and keep the chain dimension. The results show sensitivity to the joint burn-in and retained budget. Comparing solver bias specifically requires a separate numerical-accuracy check.

The archive contains Short records in `short/records/`, resumable trajectories in `trajectories/`, per-checkpoint logs in `logs/`, and the completion state in `status.json`. Paths in records and the study manifest are relative to the repository root. Each trajectory file contains 1,280 cycles. The trajectory hash in each record covers the shared Current window. The Short metrics use the window from cycle index 256 through 1,279.

## Reproduce Short

Run from the repository root. The [pinned CPU setup](../../EXPERIMENTS.md#set-up-the-cpu-environment) installs the dependencies and pins the authors’ checkout.

```sh
./scripts/setup_mfm.sh
PYTHON="$PWD/mfm_reproduction/.venv/bin/python"
"$PYTHON" -u mfm_comparison/run_budget_ablation.py \
  --out "$PWD/local-runs/sampling-budget-short" --tiers short
```

To pause, create a `stop.request` file in the new output directory. The worker saves the trajectory at a safe sampling boundary. Remove the file and run the same command to resume the study.

Regenerate the report directly from the published Short records.

```sh
"$PYTHON" mfm_comparison/compare_budgets.py \
  --records "short=$PWD/mfm_comparison/sampling_budget_ablation/short/records" \
  --out "$PWD/local-runs/short-report"
```
