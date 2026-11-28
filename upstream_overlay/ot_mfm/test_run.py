"""Checks for the intervention, geometric bridge and paper diagnostics."""

from itertools import permutations
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from mcmc_utils import max_mean_disc, stein_disc
from ot_mfm.run import cfm_data, kernel_metrics, next_temperature, pair_endpoints, relative_ess


jax.config.update("jax_enable_x64", True)


class OTMFMTests(unittest.TestCase):
    def test_assignment_is_a_minimum_cost_permutation(self):
        z = np.array([[0.0, 0.0], [2.0, 1.0], [-3.0, 0.0]])
        y = np.array([[-2.0, 0.0], [0.0, 0.0], [3.0, 2.0]])
        matched = pair_endpoints(z, y, "ot")
        np.testing.assert_array_equal(pair_endpoints(z, y, "independent"), y)
        self.assertCountEqual(map(tuple, matched), map(tuple, y))
        self.assertEqual(np.square(z - matched).sum(),
                         min(np.square(z - y[list(p)]).sum() for p in permutations(range(len(y)))))

    def test_path_endpoints_and_velocity_match_equation_nine(self):
        z = np.array([[1.0, -2.0], [3.0, 4.0]])
        y = np.array([[9.0, 3.0], [-1.0, 2.0]])
        sigma = 0.1
        np.testing.assert_allclose(cfm_data(z, y, np.zeros(2), sigma)[0], z)
        np.testing.assert_allclose(cfm_data(z, y, np.ones(2), sigma)[0], y + sigma * z)
        np.testing.assert_allclose(cfm_data(z, y, np.full(2, 0.4), sigma)[1], y - (1.0 - sigma) * z)

    def test_ess_schedule_advances_to_largest_admissible_temperature(self):
        ratios = jnp.array([-10.0, -1.0, 0.0, 5.0])
        beta = float(next_temperature(0.25, ratios, 0.85))
        self.assertGreater(beta, 0.25)
        self.assertLess(beta, 1.0)
        self.assertAlmostEqual(float(relative_ess(beta, 0.25, ratios)), 0.85, places=9)
        self.assertEqual(float(next_temperature(beta, jnp.zeros(4), 0.85)), 1.0)

    def test_blockwise_metrics_match_the_authors_implementation(self):
        rng = np.random.default_rng(17)
        x, y = rng.normal(size=(2, 130, 2))
        scores = -x
        metrics = kernel_metrics(x, scores, y)
        ksd_u, ksd_v = stein_disc(jnp.asarray(x), lambda sample: -0.5 * jnp.square(sample).sum())
        self.assertAlmostEqual(metrics["ksd_u"], float(ksd_u), places=12)
        self.assertAlmostEqual(metrics["ksd_v"], float(ksd_v), places=12)
        self.assertAlmostEqual(metrics["mmd"], float(max_mean_disc(jnp.asarray(x), jnp.asarray(y))), places=12)


if __name__ == "__main__":
    unittest.main()
