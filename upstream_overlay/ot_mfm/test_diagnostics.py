"""Reference and regression checks for frozen-chain evaluation metrics."""

import unittest

import numpy as np

from ot_mfm.diagnostics import frozen_diagnostics, scalar_diagnostics


class FrozenDiagnosticsTests(unittest.TestCase):
    def test_split_rank_diagnostics_match_arviz(self):
        rng = np.random.default_rng(2026)
        # Reference values from ArviZ 0.22.0 with axes (chain, draw).
        references = (
            (0.0, (350.8654667626802, 359.10158247246574, 1.003821137176085)),
            (0.8, (71.35511788807544, 84.71388745529242, 1.0458728097005305)),
        )
        for rho, reference in references:
            with self.subTest(rho=rho):
                values = rng.normal(size=(129, 3))
                for draw in range(1, len(values)):
                    values[draw] += rho * values[draw - 1]
                diagnostics = scalar_diagnostics(values)
                measured = [diagnostics[key] for key in ("ess_bulk", "ess_tail", "rhat")]
                np.testing.assert_allclose(measured, reference, rtol=1e-11)

    def test_each_coordinate_and_log_density_are_reported(self):
        draws = np.random.default_rng(44).normal(size=(20, 3, 2))
        density = -0.5 * np.square(draws).sum(axis=-1)
        result = frozen_diagnostics(draws, "pines", log_target_density=density)
        coordinates = result["coordinates"]
        self.assertEqual(len(coordinates["per_coordinate"]), 2)
        self.assertEqual(coordinates["bulk_ess_min"],
                         min(row["ess_bulk"] for row in coordinates["per_coordinate"]))
        self.assertEqual(result["observables"]["log_target_density"], scalar_diagnostics(density))
        self.assertEqual(result["mode_switching"]["status"], "not_applicable")
        self.assertEqual(result["mode_weight_accuracy"]["status"], "not_applicable")

    def test_map_uses_anisotropic_minority_component_geometry(self):
        centers = np.array([[0., 0.], [4., 0.]])
        variances = np.array([[0.25, 4.], [16., 0.25]])
        weights = np.array([0.75, 0.25])
        point = np.array([1.8, 0.])
        self.assertEqual(np.square(centers - point).sum(axis=1).argmin(), 0)
        draws = np.broadcast_to(point, (8, 2, 2))
        result = frozen_diagnostics(draws, "gaussian-mixture", centers=centers, variances=variances, weights=weights)
        self.assertEqual(result["mode"]["map_mode_occupancy"], [0.0, 1.0])

    def test_weight_error_uses_nonuniform_weights(self):
        draws = np.full((8, 2, 1), -100.)
        draws[-2:] = 100.
        result = frozen_diagnostics(draws, "gaussian-mixture", centers=[[-100.], [100.]],
                                    variances=[[1.], [1.]], weights=[0.2, 0.8])
        mode = result["mode"]
        self.assertEqual(mode["target_weights"], [0.2, 0.8])
        self.assertEqual(mode["estimated_weights"], [0.75, 0.25])
        self.assertAlmostEqual(mode["weight_total_variation"], 0.55)
        np.testing.assert_allclose(mode["weight_absolute_error_by_mode"], [0.55, 0.55])
        self.assertEqual(len(mode["indicator_ess"]), 2)
        self.assertIsNotNone(mode["indicator_bulk_ess_min"])

    def test_mode_responsibility_ess_tracks_variation_within_a_map_region(self):
        draws = np.random.default_rng(26).uniform(0.4, 1.2, size=(64, 3, 1))
        result = frozen_diagnostics(draws, "gaussian-mixture", centers=[[-1.], [1.]],
                                    variances=[[1.], [1.]], weights=[0.4, 0.6])
        mode = result["mode"]
        self.assertEqual(mode["map_mode_occupancy"], [0.0, 1.0])
        self.assertIsNone(mode["indicator_bulk_ess_min"])
        self.assertEqual(mode["responsibility_ess"], [
            {"mode": index, **result["observables"][f"component_responsibility_{index}"]}
            for index in range(2)
        ])
        for scope in ("bulk", "tail"):
            values = [row[f"ess_{scope}"] for row in mode["responsibility_ess"]]
            self.assertEqual(mode[f"responsibility_{scope}_ess_min"], min(values))

    def test_switches_are_counted_within_chains_and_per_update(self):
        centers = np.array([[-100.], [100.]])
        settings = dict(centers=centers, variances=[[1.], [1.]], weights=[0.6, 0.4])
        constant = np.broadcast_to(centers, (8, 2, 1))
        result = frozen_diagnostics(constant, "gaussian-mixture", **settings)
        self.assertEqual(result["mode_switching"]["switches_by_chain"], [0, 0])
        self.assertEqual(result["mode_switching"]["overall_rate"], 0.0)
        self.assertIsNone(result["mode"]["indicator_bulk_ess_min"])

        draws = centers[[[0, 0], [1, 0], [0, 1], [0, 0]]]
        locals_by_draw = centers[[[[0, 0], [0, 0], [0, 0]],
                                  [[0, 0], [1, 0], [0, 1]],
                                  [[1, 0], [1, 0], [1, 0]],
                                  [[0, 1], [0, 0], [0, 0]]]]
        details = frozen_diagnostics(draws, "gaussian-mixture", local_transition_states=locals_by_draw,
                                     **settings)["mode_switching"]
        self.assertEqual(details["switches_by_chain"], [2, 2])
        self.assertEqual(details["per_chain_rates"], [2 / 3, 2 / 3])
        self.assertEqual(details["by_update"]["local"]["switches_by_chain"], [2, 2])
        self.assertEqual(details["by_update"]["local"]["transitions_per_chain"], 6)
        self.assertEqual(details["by_update"]["global"]["switches_by_chain"], [2, 2])
        block_only = frozen_diagnostics(draws, "gaussian-mixture", pre_global_states=locals_by_draw[:, -1],
                                        **settings)["mode_switching"]["by_update"]
        self.assertEqual(block_only["local_block"]["switches_by_chain"], [0, 2])
        self.assertEqual(block_only["global"], details["by_update"]["global"])


if __name__ == "__main__":
    unittest.main()
