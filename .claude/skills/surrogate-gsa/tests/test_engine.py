"""Unit tests for the surrogate-GSA engine and the three example models.

Run:  python -m unittest discover -s .claude/skills/surrogate-gsa/tests -v
"""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / "scripts"))

from autogsa import sobol  # noqa: E402
from autogsa.distributions import ConfigError, load_inputs, sample  # noqa: E402
from autogsa.project import Project, compare  # noqa: E402
from autogsa.surrogate import run_active_learning, validate_settings  # noqa: E402

EX = SKILL / "examples"


class DistributionTests(unittest.TestCase):
    def test_lognormal_uses_arithmetic_mean_and_cov(self):
        inp = load_inputs([{"sym": "E", "distribution": "lognormal", "params": {"mean": 68.9, "cov": 0.05}}])
        x = sample(inp, 200000, 1)[:, 0]
        self.assertAlmostEqual(x.mean() / 68.9, 1.0, places=2)
        self.assertAlmostEqual(x.std() / x.mean(), 0.05, places=3)

    def test_invalid_inputs_rejected(self):
        bad = [
            [{"sym": "a", "distribution": "beta", "params": {}}],
            [{"sym": "a", "distribution": "uniform", "params": {"low": 1, "high": 1}}],
            [{"sym": "a", "distribution": "lognormal", "params": {"mean": -1, "cov": 0.1}}],
            [{"sym": "a", "distribution": "uniform", "params": {"low": 0, "high": float("nan")}}],
            [{"sym": "a", "distribution": "uniform", "params": {"low": 0, "high": 1}},
             {"sym": "a", "distribution": "uniform", "params": {"low": 0, "high": 1}}],
            [],
        ]
        for spec in bad:
            with self.assertRaises(ConfigError):
                load_inputs(spec)

    def test_invalid_active_learning_settings_rejected(self):
        ok = {"acquisition": "max_variance", "n_init": 5, "budget": 10, "pool_size": 100,
              "test_size": 10, "sobol_checkpoint_every": 5}
        validate_settings(ok, {})
        for change in ({"budget": 3}, {"n_init": 1}, {"acquisition": "ei"}, {"pool_size": 2}, {"test_size": 0}):
            with self.assertRaises(ConfigError):
                validate_settings({**ok, **change}, {})
        with self.assertRaises(ConfigError):
            validate_settings(ok, {"output_transform": "sqrt"})


class SobolEstimatorTests(unittest.TestCase):
    def test_direct_ishigami_matches_closed_form(self):
        proj = Project(EX / "ishigami")
        res = sobol.run(proj.model, proj.inputs, 2 ** 15, seed=3, bootstrap=100)
        ref = proj.config["reference"]["indices"]
        for r, q in zip(res["rows"], ref):
            self.assertAlmostEqual(r["s1"], q["s1"], delta=0.02)
            self.assertAlmostEqual(r["st"], q["st"], delta=0.02)
            self.assertLessEqual(r["s1lo"], r["s1hi"])
        self.assertEqual(res["evaluations"], 2 ** 15 * 5)

    def test_salib_backend_matches_closed_form_and_builtin(self):
        proj = Project(EX / "ishigami")
        sal = sobol.run(proj.model, proj.inputs, 2 ** 14, seed=5, bootstrap=50, estimator="salib")
        self.assertEqual(sal["estimator"], "salib")
        self.assertEqual(sal["evaluations"], 2 ** 14 * 5)
        for r, q in zip(sal["rows"], proj.config["reference"]["indices"]):
            self.assertAlmostEqual(r["s1"], q["s1"], delta=0.03)
            self.assertAlmostEqual(r["st"], q["st"], delta=0.03)
            self.assertLessEqual(r["stlo"], r["st"])
        with self.assertRaises(ValueError):
            sobol.run(proj.model, proj.inputs, 64, seed=1, estimator="morris")

    def test_additive_function_exact_and_unclipped(self):
        inp = load_inputs([{"sym": s, "distribution": "uniform", "params": {"low": 0, "high": 1}} for s in "abc"])
        res = sobol.run(lambda X: X[:, 0] + 2 * X[:, 1], inp, 2 ** 12, seed=1, bootstrap=50)
        s1 = [r["s1"] for r in res["rows"]]
        self.assertAlmostEqual(s1[0], 0.2, delta=0.02)
        self.assertAlmostEqual(s1[1], 0.8, delta=0.02)
        self.assertEqual(res["rows"][2]["st"], 0.0)
        self.assertAlmostEqual(res["interaction_share"]["estimate"], 0.0, delta=0.03)

    def test_zero_variance_raises(self):
        inp = load_inputs([{"sym": "a", "distribution": "uniform", "params": {"low": 0, "high": 1}}])
        with self.assertRaises(ValueError):
            sobol.run(lambda X: np.ones(len(X)), inp, 256, seed=1, bootstrap=0)

    def test_compare_tie_tolerance_and_ranking(self):
        ref = [{"sym": "a", "s1": 0.3, "st": 0.40}, {"sym": "b", "s1": 0.3, "st": 0.39}, {"sym": "c", "s1": 0, "st": 0.1}]
        sur = [{"sym": "a", "s1": 0.3, "st": 0.38}, {"sym": "b", "s1": 0.3, "st": 0.40}, {"sym": "c", "s1": 0, "st": 0.1}]
        out = compare(sur, ref, tol=0.05, tie_tol=0.02)
        self.assertTrue(out["st_rank_agreement"])  # a/b are tied within 0.02
        sur[2]["st"] = 0.5
        out = compare(sur, ref, tol=0.05, tie_tol=0.02)
        self.assertFalse(out["st_rank_agreement"])
        self.assertFalse(out["reference_checks_passed"])


class ModelTests(unittest.TestCase):
    def test_example_model_checks_pass(self):
        for name in ("ishigami", "ten_bar_truss", "mass_spring_damper"):
            proj = Project(EX / name)
            proj.model  # loads module
            for c in proj.module.model_checks():
                self.assertTrue(c["passed"], f"{name}: {c['name']} ({c['detail']})")

    def test_truss_inactive_vertical_area_is_weak(self):
        proj = Project(EX / "ten_bar_truss")
        x = np.array([[0.019354] * 3 + [68.9, 444.8, 444.8]])
        x2 = x.copy(); x2[0, 1] *= 1.2
        rel = abs(proj.model(x2)[0] / proj.model(x)[0] - 1)
        self.assertLess(rel, 0.01)


class ActiveLearningTests(unittest.TestCase):
    def _run(self, acq, transform="none"):
        inp = load_inputs([{"sym": s, "distribution": "uniform", "params": {"low": 1, "high": 2}} for s in "ab"])
        al = {"acquisition": acq, "n_init": 5, "budget": 12, "pool_size": 200, "test_size": 50,
              "sobol_checkpoint_every": 3}
        f = lambda X: X[:, 0] ** 2 * X[:, 1]
        return run_active_learning(f, inp, al, {"output_transform": transform, "n_restarts": 1},
                                   {"checkpoint_base_samples": 256}, seed=11, progress=lambda *_: None)

    def test_accounting_repeatability_and_all_acquisitions(self):
        for acq, tr in (("max_variance", "none"), ("variance_distance", "none"), ("log_amplitude", "log")):
            a, b = self._run(acq, tr), self._run(acq, tr)
            self.assertEqual(len(a["y_train"]), 12)
            self.assertEqual(a["model_evaluations"], {"training": 12, "held_out_test": 50})
            self.assertEqual([h["n_train"] for h in a["history"]], list(range(5, 13)))
            np.testing.assert_array_equal(a["X_train"], b["X_train"])
            self.assertEqual(len(np.unique(a["X_train"], axis=0)), 12)
            self.assertGreater(a["final_metrics"]["r2"], 0.9)

    def test_log_transform_rejects_nonpositive(self):
        inp = load_inputs([{"sym": "a", "distribution": "uniform", "params": {"low": -1, "high": 1}}])
        al = {"acquisition": "log_amplitude", "n_init": 4, "budget": 6, "pool_size": 50, "test_size": 10,
              "sobol_checkpoint_every": 2}
        with self.assertRaises(ValueError):
            run_active_learning(lambda X: X[:, 0], inp, al, {"output_transform": "log"}, {}, 1,
                                progress=lambda *_: None)


class ProjectConfigTests(unittest.TestCase):
    def test_example_projects_load_and_template_is_valid_json(self):
        for name in ("ishigami", "ten_bar_truss", "mass_spring_damper"):
            p = Project(EX / name)
            self.assertEqual(len(p.inputs), len(p.syms))
        json.loads((SKILL / "templates" / "project" / "project.json").read_text())

    def test_missing_seed_rejected(self):
        cfg = json.loads((EX / "ishigami" / "project.json").read_text())
        del cfg["seed"]
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "project.json").write_text(json.dumps(cfg))
            with self.assertRaises(ConfigError):
                Project(d)


if __name__ == "__main__":
    unittest.main()
