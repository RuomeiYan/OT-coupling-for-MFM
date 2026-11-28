# Reproduce the Gaussian MFM and OT-MFM experiments

## Set up the CPU environment

Run these commands from the repository root on macOS with Git and Python 3.11 installed.

```sh
./scripts/setup_mfm.sh
PYTHON="$PWD/mfm_reproduction/.venv/bin/python"
```

The setup script fetches the [authors’ MFM repository](https://github.com/albcab/mfm) into `mfm/` at commit `d2c69c062e2cad32287b034d48d3f47e6fdf79be`. It copies the bundled `upstream_overlay/ot_mfm/` source into the checkout and installs [pinned dependencies](mfm_reproduction/requirements-macos.txt) into `mfm_reproduction/.venv/`. The [recorded environment](mfm_reproduction/environment-recorded.txt) lists the complete versions installed for the archived run. Rerunning setup reuses the pinned checkout and matching overlay. Set `PYTHON_BIN` before running setup if Python 3.11 is installed under a different executable name.

## Run the study

The study covers the four- and sixteen-component Gaussian mixture targets with 5,000 training updates and `k_Q` equal to 5,000 or 10. Each of the four configurations uses ten seeds and three methods, for 120 trained models and 120 frozen evaluations. `original` runs the released MFM implementation. `iid` uses independent endpoint pairing under the report’s training setup. `ot` uses the same setup as `iid` with optimal transport endpoint pairing. The `ot` versus `iid` comparison measures the coupling change within that setup.

Run a short integration check in a new output directory if you need to confirm the setup.

```sh
JAX_PLATFORMS=cpu "$PYTHON" -u mfm_comparison/run_all.py \
  --out "$PWD/local-runs/gaussian-smoke" --quick --workers 1 \
  --rows 4-mode-k5000 --methods original iid ot --seeds 1 \
  --frozen-chains 4 --frozen-burn 2 --frozen-draws 8 --frozen-local-steps 5
```

Run the full study on CPU with one worker. The command gives the seed order used by the recorded queue.

```sh
RUN="$PWD/local-runs/gaussian-reproduction"
JAX_PLATFORMS=cpu "$PYTHON" -u mfm_comparison/run_all.py \
  --out "$RUN" --workers 1 \
  --rows 4-mode-k5000 4-mode-k10 16-mode-k5000 16-mode-k10 \
  --methods original iid ot \
  --seeds 1 0 1024 59049 1048576 9765625 60466176 282475249 1073741824 3486784401 \
  --production-draws 0 --production-burn 0 \
  --frozen-chains 16 --frozen-burn 64 --frozen-draws 256 --frozen-local-steps 5
```

Choose an unused `--out` path for a fresh run. Reuse an output path with the same settings to resume that run. The scheduler runs the methods serially and evaluates each row and seed’s checkpoints after training. Each frozen evaluation uses 16 chains, 64 burn-in cycles, and 256 retained cycles, with five local updates and one global proposal per cycle. Keep other experiment jobs idle for runtime and ESS-per-second comparisons. The per-run records and `full/execution.jsonl` record timing scope and job overlap. Runtime also depends on the machine.

Fresh direct-flow records, checkpoints, logs, and reports are written under `$RUN/full/`. Original MFM reproduction records and checkpoints are written under `$RUN/baseline/full/`. Frozen records, the inventory, and the combined report are written to `$RUN/frozen-v2/full/n16-b64-d256-q5/`.

## Regenerate comparisons from saved records

The paired reports can be regenerated independently of training and checkpoint evaluation. `compare.py` recursively reads per-seed JSON records and writes `comparison.json` and `comparison.md`. Use a separate report directory to preserve the archived reports.

```sh
ARCHIVE="$PWD/mfm_comparison/results/metrics-restart-2026-11-26"
"$PYTHON" mfm_comparison/compare.py "$ARCHIVE/full/records" \
  --out "$PWD/local-runs/archived-direct-flow-report"
"$PYTHON" mfm_comparison/compare.py "$ARCHIVE/frozen-v2/full/n16-b64-d256-q5/records" \
  --out "$PWD/local-runs/archived-combined-report"
```

To generate fresh frozen trajectories from the archived checkpoints, run the saved-checkpoint evaluator with the same frozen budget and a new `--out`. The evaluator tracks available and compatible checkpoints in `inventory.json`. Use `--exclusive-timing` only for a serial batch with exclusive use of the experiment resources.

```sh
JAX_PLATFORMS=cpu "$PYTHON" -u mfm_comparison/evaluate_saved.py \
  --comparison-root "$ARCHIVE/full" --baseline-root "$ARCHIVE/baseline/full" \
  --out "$PWD/local-runs/archived-checkpoint-reevaluation" \
  --rows 4-mode-k5000 4-mode-k10 16-mode-k5000 16-mode-k10 \
  --seeds 1 0 1024 59049 1048576 9765625 60466176 282475249 1073741824 3486784401 \
  --methods original iid ot --chains 16 --burn 64 --draws 256 --production-local-steps 5
```

## Archived outputs and provenance

- The `metrics-restart-2026-11-26` run contains all 120 direct-flow records and all 120 frozen evaluations. It includes the [training settings](mfm_comparison/results/metrics-restart-2026-11-26/full/settings.json), [direct-flow comparison](mfm_comparison/results/metrics-restart-2026-11-26/full/report/comparison.md), [combined comparison](mfm_comparison/results/metrics-restart-2026-11-26/frozen-v2/full/n16-b64-d256-q5/report/comparison.md), and [frozen inventory](mfm_comparison/results/metrics-restart-2026-11-26/frozen-v2/full/n16-b64-d256-q5/inventory.json). The main run also contains 120 parameter checkpoints and 80 saved IID and OT draw arrays from direct-flow evaluation. The frozen-chain trajectories were summarized during evaluation.
- The [direct-flow smoke report](mfm_comparison/results/metrics-restart-2026-11-26/smoke/quick/report/comparison.md) and [frozen smoke report](mfm_comparison/results/metrics-restart-2026-11-26/smoke/frozen-v2/quick/n4-b2-d8-q5/report/comparison.md) use the small integration-check budget. Earlier standalone and legacy results are kept under `mfm_comparison/results/{full,quick,frozen}`, `mfm_comparison/results/archive/metrics-pilot-2026-11-26/`, and `mfm_reproduction/results/{full,quick}`.
- Published metadata normalizes machine-specific paths and host identifiers. Canonical `details` paths are relative to each training record. Runtime lock and PID files are omitted from the archive. Use the relative archive structure and the explicit roots in the commands above when working with the exported files.

See the [comparison documentation](mfm_comparison/README.md) for metric definitions and timing rules, and the [baseline documentation](mfm_reproduction/README.md) for the paper reproduction settings.
