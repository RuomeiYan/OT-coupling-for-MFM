import unittest
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.ode import odeint

from evaluation_timing import efficiency_metrics, frozen_timing_contexts
from ode_work import counted_odeint, scalar_ode_metrics, summarize_solves


jax.config.update("jax_enable_x64", True)


class OdeWorkTests(unittest.TestCase):
    def test_counts_the_original_rhs_calls_including_rejected_steps(self):
        calls = []

        def rhs(state, time):
            return (-90 * (state[0] - jnp.cos(30 * time)), jnp.sin(time))

        def counted_reference(state, time):
            jax.debug.callback(lambda t: calls.append(float(t)), time)
            return rhs(state, time)

        initial = (jnp.array(2.0), jnp.array(0.0))
        times = jnp.linspace(0, 1, 5)
        expected = jax.block_until_ready(odeint(counted_reference, initial, times, rtol=1e-5, atol=1e-5, mxstep=1000))
        jax.effects_barrier()
        actual, counters = jax.block_until_ready(counted_odeint(rhs, initial, times))
        for before, after in zip(expected, actual, strict=True):
            np.testing.assert_allclose(before, after, rtol=1e-10, atol=1e-11)
        accepted, rejected, nfe, completed = map(int, counters)
        self.assertTrue(completed)
        self.assertGreater(rejected, 0)
        self.assertEqual(nfe, len(calls))
        self.assertEqual(nfe, 2 + 6 * (accepted + rejected))

    def test_incomplete_and_missing_counts_do_not_enter_comparisons(self):
        incomplete = summarize_solves([(1, 2, 20, 0)])
        self.assertEqual(incomplete["steps_total"], 3)
        for status in ("unavailable", incomplete["status"]):
            self.assertTrue(all(value is None for value in scalar_ode_metrics({"status": status}).values()))

    def test_replay_counts_both_augmentations_for_the_unchanged_global_kernel(self):
        from frozen_metrics import GeometricBridge
        from frozen_sampling import measure_frozen_sample
        from ode_work import frozen_ode_work
        from ot_mfm.run import frozen_sample

        def log_target(x):
            return -(x**2).sum() / 2

        target = SimpleNamespace(logprior=log_target, logprob=log_target, log_ratio=lambda x: log_target(x) - log_target(x))
        initial = jnp.array([[.1, .2], [-.3, .4], [-.9, .4], [.4, -.7]])
        bridge = GeometricBridge(initial, target)
        args = SimpleNamespace(dim=2, sigma=1e-4, hutchs=False, mala_step=.2,
                               production_local_steps=2, burn=2, draws=4)
        times = jnp.linspace(0, 1, 5)
        key = jax.random.PRNGKey(1)

        def field(scale, x, t):
            return scale * x * jnp.sin(t)

        def integrate(rhs, value):
            return odeint(rhs, value, times, rtol=1e-5, atol=1e-5, mxstep=1000)

        params = jnp.array(.2)
        old, _ = frozen_sample(args, bridge, field, integrate, initial, key, params)
        new = measure_frozen_sample(args, bridge, field, integrate, initial, key, params,
                                    capture_modes=True, capture_ode=True)
        np.testing.assert_array_equal(old["samples"], new["samples"])
        work = frozen_ode_work(args, bridge, field, params, times, new["telemetry"])
        self.assertEqual(work["status"], "available")
        for direction in ("forward", "inverse"):
            self.assertEqual(work["directions"][direction]["solves"], 24)
            self.assertEqual(work["phases"]["burn_in"][direction]["solves"], 8)
            self.assertEqual(work["phases"]["retained"][direction]["solves"], 16)
        self.assertEqual(work["aggregate"]["nfe_total"], 96 + 6 * work["aggregate"]["steps_total"])


class TimingTests(unittest.TestCase):
    def test_end_to_end_counts_each_stage_once(self):
        phases = dict(setup_seconds=2, compile_and_warmup_seconds=5, burn_in_seconds=3,
                      retained_sampling_seconds=10)
        actual = efficiency_metrics(240, 120, phases, training_seconds=100)
        self.assertEqual(actual["end_to_end_seconds"], 120)
        self.assertEqual(actual["ess_per_total_second"], 2)
        self.assertEqual(actual["mode_ess_per_total_second"], 1)
        self.assertEqual(actual["ess_per_sampling_second"], 24)
        self.assertIsNone(efficiency_metrics(240, 120, phases, None)["end_to_end_seconds"])

    def test_training_provenance_required_for_paired_end_to_end_timing(self):
        protocol = dict(sampler="test", chains=16, draws=64, burn=32, local_steps=5, ode={"rtol": 1e-5})
        contexts = frozen_timing_contexts(protocol, {"backend": "cpu"}, True, {})
        self.assertTrue(contexts["frozen_sampling_seconds"]["exclusive"])
        self.assertNotIn("ess_per_total_second", contexts)


if __name__ == "__main__":
    unittest.main()
