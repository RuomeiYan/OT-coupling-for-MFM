# Compare MFM and OT-MFM

Run the comparison from the repository root with Python and SciPy installed. This command reads the [completed study](results/metrics-restart-2026-11-26/frozen-v2/full/n16-b64-d256-q5/report/comparison.md).

```bash
python mfm_comparison/compare.py \
  mfm_comparison/results/metrics-restart-2026-11-26/frozen-v2/full/n16-b64-d256-q5/records \
  --out local-runs/combined-report
```

The command recursively reads one JSON record per case, condition, seed and method. The optional `condition` field lets several experimental settings share a case name. Use the same condition label for methods evaluated under matching settings.

```json
{
  "case": "4-mode",
  "condition": "K=5000,kQ=100",
  "seed": 1,
  "method": "ot",
  "timing_scope": "training and common evaluation",
  "execution": {"timing_valid": false, "worker_limit": 2},
  "metrics": {"mmd": 0.0011, "wall_seconds": 21.0}
}
```

`comparison.md` gives the paired results and `comparison.json` includes the exact seed lists. The method can be `original`, `iid` or `ot`. Each difference is OT minus the reference on the same finite seed pairs. MMD is primary for Gaussian mixtures, and KSD U and V are primary for the higher-dimensional cases. Negative KSD U estimates are preserved.

Scientific metrics use finite seed pairs with compatible evaluation protocols. Timing and ESS per second additionally require matching per-metric timing scopes, environments, and budgets, with exclusive execution recorded for both methods. Parallel-mode records and recovered artifacts with uncertain timing provenance carry `execution.timing_valid: false`. Historical raw timings remain available in each run record. The report records the seeds excluded from each paired analysis and the relevant compatibility check.

The report shows a two-sided 95% paired t interval when at least two usable pairs are available. A directional result requires an interval entirely on one side of zero. Individual intervals are unadjusted for multiple comparisons. OT versus IID is the primary comparison for the coupling effect.

## Run the paired experiments

Use the pinned Python environment described in `../mfm_reproduction/README.md`. From this directory, run a four-mode integration check, then launch the serial Gaussian study.

```bash
python run_all.py --out results/metrics-smoke --quick --rows 4-mode-k5000 --seeds 1 --frozen-chains 4 --frozen-burn 2 --frozen-draws 8
python run_all.py --out results/metrics-study --workers 1 --frozen-burn 64 --frozen-draws 256
```

The default study covers both Gaussian targets and both training settings in Table 1, with the ten seeds from the authors' script. Use `--all-rows` to also run Table 2, or `--rows` to select settings. A fresh `--out` trains all selected methods from scratch, including ORIGINAL. Reusing that output resumes saved runs. The direct-flow report is under `full/report/`, and the combined report for the command above is under `frozen-v2/full/n16-b64-d256-q5/report/`.

`--workers 1` is the serial default. The scheduler trains each group, then evaluates its saved checkpoints with all training workers idle. A project lock prevents a second `run_all.py` study from overlapping. If using `--workers 2`, training times are excluded from paired efficiency comparisons.

The [execution audit](results/metrics-restart-2026-11-26/full/execution.jsonl) records queue sessions, job attempts, UTC start and finish times, overlap, and exclusive frozen evaluations. Each training record includes its own `execution` metadata. The `overlapped_with` list identifies other attempts by condition, seed and method. Use the run's `stop.request` file to finish the active jobs and leave the rest queued for a later invocation. Remove the request file before resuming.

Each frozen evaluation uses a fixed flow and target with matched initial states, random keys, and local/global update schedules. The completed study used 16 chains, 64 burn-in cycles, and 256 retained cycles, with five local updates per global proposal. The budget is included in the output path and result labels. `--skip-frozen-evaluation` runs the training and direct-flow evaluation only.

The original MFM algorithm already uses independent endpoint pairing. The `original` label here specifically means the released MFM script, which defaults to the constant-noise CFM interpolation and its own tempering and initialization. The `iid` label means independent pairing under the report's geometric tempering and shrinking-noise CFM path. In the four-mode target the report starts annealing at a Gaussian with standard deviation 16, and the released script initializes the chains at a standard Gaussian. The report's flow reference still uses a standard Gaussian. `ot` shares the report settings with `iid` and uses exact squared-distance assignment for the endpoints. Compare `ot` with `original` for the overall change in sample quality, and with `iid` to isolate pairing. Training and wall times for the report arms use the same scope, including the assignment. The author script uses a separate timing scope.

## Evaluate saved checkpoints

Run this command from `mfm_comparison/` with the pinned MFM environment from `../mfm_reproduction/README.md`. It uses the completed study's checkpoints and writes a separate frozen evaluation with the same budget. Use `--exclusive-timing` only when the entire evaluation batch has exclusive use of the experimental resources.

```sh
ARCHIVE=results/metrics-restart-2026-11-26
JAX_PLATFORMS=cpu python evaluate_saved.py \
  --comparison-root "$ARCHIVE/full" --baseline-root "$ARCHIVE/baseline/full" \
  --out ../local-runs/checkpoint-reevaluation \
  --rows 4-mode-k5000 4-mode-k10 16-mode-k5000 16-mode-k10 \
  --chains 16 --burn 64 --draws 256 --production-local-steps 5
```

Add `--seeds` to choose training seeds. For training saved under a custom `--out`, pass both `--comparison-root results/metrics-study/full` and `--baseline-root results/metrics-study/baseline/full`. The evaluator freezes each checkpoint at the common exact-trace production kernel and uses the existing matched initial-state and sampling key convention. The inventory lists available, missing and incompatible checkpoints. Each record carries the training and wall times and the direct-flow MMD, KSD U and KSD V.

### Additional metrics

| Metric | Definition and interpretation |
| --- | --- |
| Effective sample size | Rank-normalized bulk ESS estimates the number of independent draws with equivalent precision after accounting for autocorrelation across split chains. Tail ESS is the smaller ESS of the 5% and 95% quantile indicators. The record contains bulk and tail ESS for each coordinate, log target density, and each soft posterior mode responsibility. Binary MAP-indicator ESS is supplementary. Scalar fields include minimum and median coordinate bulk ESS, minimum coordinate tail ESS, and minimum responsibility ESS. An unestimable value is `null`. |
| ESS per second | Sampling-only ESS/sec divides minimum coordinate bulk ESS by retained-cycle time. End-to-end ESS/sec divides by training time plus frozen setup, compilation and warm-up, burn-in, and retained-cycle times. OT assignment is included in the training time and is itemized separately. Mode ESS/sec uses the minimum soft-responsibility bulk ESS. |
| Mode switching rate | Label each Gaussian-mixture state by the maximum posterior component responsibility, using the target weights and covariances. The numerator counts consecutive retained states with different labels within each chain, and the denominator is the number of consecutive retained pairs. The record gives overall and per-chain rates and per-chain counts. It also counts mode changes separately across individual local updates and global proposals within those retained intervals. Interpret more switching alongside ESS and mode weight accuracy. |
| Mode weight error | The estimate for component \(j\) is the mean posterior responsibility \(\hat w_j\) across retained draws and chains. TV error is \(\tfrac12\sum_j\lvert\hat w_j-w_j\rvert\), using the actual target weights. The record gives true weights, soft estimates, absolute errors by mode, and supplementary MAP occupancy. Lower TV means mixture proportions are closer to the target. |
| ODE integration work | Report mean, median and total adaptive step attempts and RHS evaluations. The detailed data separate accepted and rejected steps, forward and inverse augmented solves, and the burn-in and retained phases. Lower counts mean lower numerical integration effort at matched precision, tolerances and solver settings. |

The ESS implementation preserves the draw and chain axes and was checked against ArviZ 0.22.0 on independent, autocorrelated, tied, binary and separated-chain fixtures. Mode metrics are marked not applicable for nonmixture targets. Inspect rank-normalized split R̂ and the individual observables before interpreting ESS or declaring that a chain explores all modes.

Frozen retained time starts after JIT compilation and a disposable warm-up using a copy of the first cycle key. The original state and random key are used for the measured trajectory. Burn-in has its own timer. Timed cycles include numerical transitions, synchronization and state recording. Checkpoint loading, direct-flow diagnostics, plotting, result serialization, and untimed solver replay are excluded from ESS/sec denominators. End-to-end pairs require comparable training timing as well as comparable frozen timing. With archived training timings of incomplete provenance, the raw value is recorded and the report marks the comparison as unverified.

Both frozen ODE directions integrate position and log-Jacobian. The evaluator keeps the stock JAX solver in the measured trajectory, then replays the same global proposals with the same Dormand–Prince loop and extra counters. It checks that the replay reproduces proposed positions and acceptance decisions. For JAX 0.4.38, the RHS is called twice during initialization and six times per attempted step, including rejected attempts. A unit test counts RHS calls in stock `odeint` to verify the exact relation. The sampling timer excludes replay. Counts cover frozen burn-in and retained proposals, with separate totals for each phase. The online-training notebook's ODE-step reduction uses a different measurement phase.

Saved checkpoints support fresh frozen trajectories and all five metrics. Prior frozen summaries lack the states and separated timers needed to backfill them directly. Missing or incompatible checkpoints are listed in the inventory. Archived training logs also cannot reconstruct ODE work performed during training or earlier direct-flow generation. Those measurements require new instrumentation of those stages.
