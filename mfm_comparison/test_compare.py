import json
import tempfile
import unittest
from pathlib import Path

from compare import compare, load_runs, primary_frozen_metrics, render_markdown


def timing_contexts(*metrics, scope="common evaluation", draws=64, backend="cpu", exclusive=True):
    context = {"scope": scope, "budget": {"draws": draws}, "environment": {"backend": backend},
               "exclusive": exclusive}
    return dict.fromkeys(metrics, context)


def evaluation_protocol(*, draws=64, rtol=1e-5, direct_samples=12800):
    return {"sampler": "exact frozen", "chains": 16, "draws": draws, "burn": 32, "local_steps": 5,
            "evaluation_seed": 1, "seed_derivation": "test", "direct_flow": {"samples": direct_samples},
            "ode": {"solver": "dopri5", "rtol": rtol, "atol": 1e-5, "mxstep": 1000,
                    "dtype": "float64", "trace": "exact", "count_method": "counted evaluations"}}


class PairingTest(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.directory = Path(workspace.name)

    def record(self, method, seed, metrics, *, case="4-mode", condition="", timing_scope=None, execution=None,
               contexts=None, protocol=None):
        path = self.directory / f"{case}-{condition}-{method}-{seed}.json"
        record = dict(case=case, condition=condition, seed=seed, method=method,
                      timing_scope=timing_scope, metrics=metrics)
        if execution is not None:
            record["execution"] = execution
        if contexts is not None:
            record["timing_contexts"] = contexts
        if protocol is not None:
            record["evaluation_protocol"] = protocol
        path.write_text(json.dumps(record))

    def test_paired_intervals_and_runtime_scopes(self):
        effects = [(1, 0.010, 0.0035, 0.003), (2, 0.013, 0.004, 0.004), (3, 0.016, 0.0045, 0.005)]
        for seed, original, iid, ot in effects:
            self.record("original", seed, {"mmd": original, "wall_seconds": 90},
                        contexts=timing_contexts("wall_seconds", scope="all upstream output"))
            self.record("iid", seed, {"mmd": iid, "wall_seconds": 20}, contexts=timing_contexts("wall_seconds"))
            self.record("ot", seed, {"mmd": ot, "wall_seconds": 21}, contexts=timing_contexts("wall_seconds"))
        self.record("original", 8, {"mmd": 0.5})

        result = compare(load_runs(self.directory))
        comparison = result["cases"][0]["comparisons"]
        original = comparison["original"]["metrics"]
        iid = comparison["iid"]["metrics"]
        self.assertEqual(original["mmd"]["n"], 3)
        self.assertAlmostEqual(original["mmd"]["mean_difference"], -0.009)
        self.assertAlmostEqual(original["mmd"]["relative_difference_percent"], -0.009 / 0.013 * 100)
        self.assertLess(original["mmd"]["ci95"][1], 0)
        self.assertEqual(original["mmd"]["assessment"], "ot_improved")
        self.assertEqual(iid["mmd"]["assessment"], "inconclusive")
        self.assertEqual(iid["wall_seconds"]["assessment"], "ot_worse")
        self.assertEqual(original["wall_seconds"]["scope_excluded_seeds"], [1, 2, 3])
        self.assertIsNone(original["wall_seconds"]["ci95"])
        self.assertIn("Different timing scopes", render_markdown(result))
        rendered = render_markdown(result)
        self.assertLess(rendered.index("OT versus IID"), rendered.index("OT versus ORIGINAL"))
        self.assertIn("**mmd** | 3/3 | 1, 2, 3", rendered)

    def test_conditions_and_finite_pairs(self):
        self.record("original", 1, {"ksd_u": 0.25}, case="pines", condition="hte")
        self.record("ot", 1, {"ksd_u": -0.25}, case="pines", condition="hte")
        self.record("original", 2, {"ksd_u": float("nan")}, case="pines", condition="hte")
        self.record("ot", 2, {"ksd_u": -0.6}, case="pines", condition="hte")
        self.record("iid", 1, {"ksd_u": 0.2}, case="pines", condition="exact")
        cases = compare(load_runs(self.directory))["cases"]
        self.assertEqual([case["condition"] for case in cases], ["exact", "hte"])
        exact, hte = cases
        self.assertEqual(hte["primary_metrics"], ["ksd_u", "ksd_v"])
        self.assertEqual(exact["comparisons"]["iid"]["common_seeds"], [])
        ksd = hte["comparisons"]["original"]["metrics"]["ksd_u"]
        self.assertEqual(ksd["excluded_seeds"], [2])
        self.assertEqual(ksd["mean_ot"], -0.25)
        self.assertEqual(ksd["assessment"], "insufficient_data")
        self.assertIsNone(ksd["ci95"])
        self.assertIsNone(ksd["relative_difference_percent"])

    def test_parallel_quality_pairs_and_exclusive_timing_pairs(self):
        timings = ("wall_seconds", "training_seconds", "assignment_seconds",
                   "ess_per_sampling_second", "ess_per_total_second")
        parallel = {"timing_valid": False, "worker_limit": 2}
        serial = {"timing_valid": True, "worker_limit": 1}
        for seed, iid_execution, ot_execution in ((1, parallel, parallel), (2, None, parallel), (3, None, serial)):
            self.record("iid", seed, dict.fromkeys((*timings, "mmd", "bulk_ess"), 10),
                        execution=iid_execution, contexts=timing_contexts(*timings))
            self.record("ot", seed, dict.fromkeys((*timings, "mmd", "bulk_ess"), 8),
                        execution=ot_execution, contexts=timing_contexts(*timings))

        result = compare(load_runs(self.directory))
        metrics = result["cases"][0]["comparisons"]["iid"]["metrics"]
        for metric in ("mmd", "bulk_ess"):
            self.assertEqual(metrics[metric]["seeds"], [1, 2, 3])
            self.assertEqual(metrics[metric]["nonexclusive_excluded_seeds"], [])
        for metric in timings:
            self.assertEqual(metrics[metric]["seeds"], [3])
            self.assertEqual(metrics[metric]["nonexclusive_excluded_seeds"], [1, 2])

        self.record("original", 1, {"wall_seconds": 20}, timing_scope="common evaluation", execution=parallel)
        exclusive = compare(load_runs(self.directory))
        wall = exclusive["cases"][0]["comparisons"]["original"]["metrics"]["wall_seconds"]
        self.assertEqual(wall["assessment"], "nonexclusive_timing")
        self.assertIsNone(wall["ci95"])
        self.assertIn("Non-exclusive timing excluded", render_markdown(exclusive))

    def test_frozen_efficiency_requires_comparable_context_for_each_metric(self):
        sampling = "ess_per_sampling_second"
        total = "ess_per_total_second"
        metrics = {sampling: 5, total: 3, "ess_bulk_min": 70}
        baseline = timing_contexts(sampling, total)
        for seed, contexts in (
            (1, baseline),
            (2, timing_contexts(sampling, total, draws=100)),
            (3, timing_contexts(sampling, total, backend="gpu")),
            (4, {**baseline, **timing_contexts(total, scope="training already includes assignment")}),
            (5, None),
            (6, timing_contexts(sampling, total, exclusive=False)),
        ):
            self.record("iid", seed, metrics, contexts=baseline, protocol=evaluation_protocol())
            self.record("ot", seed, metrics, timing_scope="common evaluation", contexts=contexts,
                        protocol=evaluation_protocol())
        result = compare(load_runs(self.directory))
        case = result["cases"][0]
        self.assertIn(sampling, case["primary_metrics"])
        paired = case["comparisons"]["iid"]["metrics"]
        self.assertEqual(paired["ess_bulk_min"]["seeds"], [1, 2, 3, 4, 5, 6])
        self.assertEqual(paired[sampling]["seeds"], [1, 4])
        self.assertEqual(paired[total]["seeds"], [1])
        self.assertEqual(paired[total]["scope_excluded_seeds"], [4])
        self.assertEqual(paired[total]["timing_unverified_seeds"], [5])
        self.assertEqual(paired[total]["budget_excluded_seeds"], [2])
        self.assertEqual(paired[total]["environment_excluded_seeds"], [3])
        self.assertEqual(paired[total]["nonexclusive_excluded_seeds"], [6])

    def test_actual_ode_and_frozen_metrics_require_matched_protocols_independent_of_mmd(self):
        metrics = {"mmd": 0.1, "ess_bulk_min": 70, "nfe_total": 100}
        baseline = evaluation_protocol()
        missing_count_source = evaluation_protocol()
        missing_count_source["ode"]["count_method"] = None
        for seed, protocol in (
            (1, baseline), (2, evaluation_protocol(draws=100)), (3, evaluation_protocol(rtol=1e-7)),
            (4, evaluation_protocol(direct_samples=6000)), (5, None), (6, missing_count_source),
        ):
            self.record("iid", seed, metrics, protocol=missing_count_source if seed == 6 else baseline)
            self.record("ot", seed, metrics, protocol=protocol)
        result = compare(load_runs(self.directory))
        paired = result["cases"][0]["comparisons"]["iid"]["metrics"]
        self.assertEqual(paired["mmd"]["seeds"], [1, 2, 3, 6])
        self.assertEqual(paired["mmd"]["protocol_excluded_seeds"], [4])
        self.assertEqual(paired["nfe_total"]["seeds"], [1, 4])
        self.assertEqual(paired["nfe_total"]["solver_excluded_seeds"], [3])
        self.assertEqual(paired["nfe_total"]["protocol_unverified_seeds"], [5, 6])
        self.assertEqual(paired["ess_bulk_min"]["seeds"], [1, 4, 6])
        self.assertEqual(paired["ess_bulk_min"]["protocol_excluded_seeds"], [2, 3])
        rendered = render_markdown(result)
        for title in ("Distribution accuracy", "MCMC mixing and effective sample size", "Computational sampling efficiency",
                      "ODE integration efficiency", "Runtime breakdown"):
            self.assertIn(f"#### {title}", rendered)

    def test_legacy_non_timing_metrics_survive_with_unverified_timings(self):
        metrics = {"mmd": 0.1, "bulk_ess": 70, "wall_seconds": 100}
        for method in ("iid", "ot"):
            self.record(method, 1, metrics, timing_scope="legacy frozen and direct flow")
        result = compare(load_runs(self.directory))
        paired = result["cases"][0]["comparisons"]["iid"]["metrics"]
        self.assertEqual(paired["mmd"]["seeds"], [1])
        self.assertEqual(paired["bulk_ess"]["seeds"], [1])
        self.assertEqual(paired["wall_seconds"]["timing_unverified_seeds"], [1])
        self.assertIn("Timing metadata unavailable", render_markdown(result))

    def test_historical_map_mode_ess_is_not_pooled_with_new_responsibility_ess(self):
        historical = {"ess_mode_min": 20, "mode_ess_per_sampling_second": 4}
        current = {"ess_mode_min": 30, "ess_mode_responsibility_min": 30, "mode_ess_per_sampling_second": 6}
        protocol = evaluation_protocol()
        contexts = timing_contexts("mode_ess_per_sampling_second")

        self.record("ot", 1, historical, protocol=protocol, contexts=contexts)
        self.record("iid", 1, historical, protocol=protocol, contexts=contexts)
        paired = compare(load_runs(self.directory))["cases"][0]["comparisons"]["iid"]["metrics"]
        self.assertEqual(paired["ess_mode_min"]["seeds"], [1])

        self.record("ot", 2, current, protocol=protocol, contexts=contexts)
        self.record("iid", 2, historical, protocol=protocol, contexts=contexts)
        self.record("ot", 3, current, protocol=protocol, contexts=contexts)
        self.record("iid", 3, current, protocol=protocol, contexts=contexts)
        result = compare(load_runs(self.directory))
        paired = result["cases"][0]["comparisons"]["iid"]["metrics"]
        for metric in ("ess_mode_min", "mode_ess_per_sampling_second"):
            self.assertEqual(paired[metric]["seeds"], [3])
            self.assertEqual(paired[metric]["protocol_excluded_seeds"], [1, 2])
        self.assertEqual(paired["ess_mode_responsibility_min"]["seeds"], [3])
        self.assertIn("ess_mode_responsibility_min", render_markdown(result))

    def test_extracts_extended_frozen_metrics_without_replacing_legacy_ess(self):
        diagnostics = {
            "coordinates": {"bulk_ess_min": 12, "bulk_ess_median": 18, "tail_ess_min": 24},
            "observables": {
                "legacy": {"ess_bulk": 10, "ess_tail": None, "rhat": 1.02},
                "log_target_density": {"ess_bulk": 21, "ess_tail": 30},
            },
            "primary_observables": ["legacy"],
            "mode": {"map_mode_switches_by_chain": [2, 3], "weight_total_variation": 0.2,
                     "indicator_bulk_ess_min": 9, "indicator_tail_ess_min": None,
                     "responsibility_bulk_ess_min": 16, "responsibility_tail_ess_min": 20},
            "mode_switching": {"overall_rate": 0.5,
                               "by_update": {"global": {"overall_rate": 0.6},
                                             "local_block": {"overall_rate": 0.01}}},
        }
        metrics = primary_frozen_metrics(diagnostics)
        self.assertEqual(metrics["bulk_ess"], 10)
        self.assertEqual(metrics["ess_bulk_min"], 12)
        self.assertEqual(metrics["ess_log_density"], 21)
        self.assertEqual(metrics["ess_mode_min"], 16)
        self.assertEqual(metrics["ess_mode_responsibility_min"], 16)
        self.assertEqual(metrics["ess_mode_tail_min"], 20)
        self.assertEqual(metrics["ess_mode_indicator_min"], 9)
        self.assertIsNone(metrics["ess_mode_indicator_tail_min"])
        self.assertEqual(metrics["mode_switching_rate"], 0.5)
        self.assertEqual(metrics["global_mode_switching_rate"], 0.6)
        self.assertEqual(metrics["local_block_mode_switching_rate"], 0.01)
        self.assertIsNone(metrics["local_mode_switching_rate"])


if __name__ == "__main__":
    unittest.main()
