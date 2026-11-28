# OT-coupled Markovian Flow Matching

This implementation follows Section 4 of the STAT 535 theory report. After each online MCMC update, it draws a fresh standard Gaussian reference batch and solves the exact squared-Euclidean assignment with SciPy. The independent arm keeps the original batch order. Both arms use the report’s shrinking-noise CFM path, the same random streams, the same score-skip network, and the upstream MALA and latent random-walk kernels. The optimizer receives the already matched endpoints and differentiates the CFM loss with respect to the network alone.

The annealing base is the report’s scale-16 Gaussian for the four-mode target, the standard Gaussian for the 16-mode and Allen–Cahn targets, and the Gaussian-process prior for the pines data. The flow reference is standard Gaussian in every case. The 16-mode target follows the released code’s seeded construction. The Cox data and both high-dimensional target densities come from the upstream repository.

From the upstream repository root, use the local Python environment prepared for the MFM reproduction. This runs a small integration check through both pairings and frozen sampling.

```sh
JAX_PLATFORMS=cpu python -m ot_mfm.run --example 4-mode --pairing both \
  --train-steps 8 --k-q 2 --particles 8 --width 12 --fourier 8 \
  --eval-samples 16 --anneal-ess 0.7 --production-local-steps 2 \
  --burn 1 --draws 3 --out /tmp/ot_mfm_demo
```

For paper metrics alone, use `--draws 0`. Set `--example` to `4-mode`, `gaussian-mixture`, `phi-four`, or `pines`. Change the seed and training schedule with `--seed`, `--train-steps`, and `--k-q`. `--hutchs` enables the author’s trace estimator for adaptation and direct-flow evaluations. The frozen sampler uses the exact trace with numerical ODE integration. Each production cycle uses `--production-local-steps` local moves and one global move. To isolate the endpoint-pairing effect on saved training data, supply the same `--fixed-bank /absolute/path/to/mcmc_points.npy` to both arms.

Each run writes a configuration, per-arm summaries, fitted parameters and direct flow samples. The summaries include the same RBF MMD and IMQ KSD statistics as the upstream evaluation, plus setup, learning, assignment, evaluation and optional frozen-sampling times. Assignment is included in learning time. Frozen draws provide bulk and tail ESS and rank-normalized R-hat for coordinates and named observables, plus mode switches for the mixtures. The reported ESS per total second is the minimum bulk ESS across the task's primary observables divided by the sum of the setup, training, direct-flow evaluation and frozen-sampling times for that arm. The summary lists the selected observables and leaves the rate undefined if any required ESS is undefined.

Smooth CFM endpoints make the direct-flow diagnostics a separate outcome from the frozen MCMC diagnostics. The upstream ODE solver exposes terminal states and log Jacobians. The reported global proposal counts can be used to count integrations, two per proposal, while adaptive solver subdivisions are unavailable.

The independent arm isolates the effect of pairing under the report protocol. The separate reproduction of the original MFM benchmark uses the upstream training target bridge, loss path and evaluation scope. The comparison runner launches each arm in its own process to limit shared compilation effects in timings.

```sh
python -m unittest ot_mfm.test_run
```
