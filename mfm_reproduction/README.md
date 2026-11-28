# MFM reproduction

`run.py` runs the eight MFM rows of Tables 1 and 2, using the authors’ `multi_modal.py` and the full evaluation sample sizes. The default source is the sibling `mfm` checkout. The Allen–Cahn runs explicitly use the width 256 specified in Appendix C.5. The two `k_Q=1000` rows use Hutchinson trace estimation as identified by the matching results in Appendix C.5–C.6. The two `k_Q=K` rows use the same flag following the authors’ README. Those rows have zero global training updates, so the flag affects only evaluation after training.

Set up a local CPU environment with Python 3.11 from this directory.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-macos.txt
```

Run one full-size seed per row, continue with all ten author seeds, or choose one row.

```bash
.venv/bin/python -u run.py --seeds 0
.venv/bin/python -u run.py
.venv/bin/python -u run.py --rows 4-mode-k10 --seeds 0
```

For a quick end-to-end test, use `.venv/bin/python -u run.py --quick --rows 4-mode-k10`. The smoke test uses 12 updates and a smaller evaluation sample and writes to `results/quick`.

Each full-size run writes a log and a JSON result under `results/full`. Run the same command again to skip saved results and retry missing runs. `summary.json` tracks completed seeds and compares the metrics for direct flow samples with the reported paper rows. It uses the authors’ code convention of a mean plus or minus 1.96 times the population standard deviation. The per-seed JSON also preserves the importance-resampled metrics and the end-to-end runtime of the authors’ training and evaluation function. W&B is disabled. The original publication used an NVIDIA V100, so compare CPU training times with that hardware difference in mind.
