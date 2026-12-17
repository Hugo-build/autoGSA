"""Offline checks for the optional mcFAST example."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

SKILL = Path(__file__).resolve().parents[1]
ROOT = SKILL.parents[2]
sys.path.insert(0, str(SKILL / "scripts"))
sys.path.insert(0, str(ROOT))

from autogsa.project import Project
from autogsa.surrogate import validate_settings
from projects.openfast_volturnus.read_peak import peak


class OpenFASTTests(unittest.TestCase):
    def test_project(self):
        project = Project(ROOT / "projects/openfast_volturnus")
        validate_settings(project.config["active_learning"], project.config["surrogate"])
        self.assertEqual(project.syms, ["U", "Hs", "Tp"])
        evaluate = project.model
        with patch.object(project.module, "run_sample", side_effect=[1., 2.]) as run:
            np.testing.assert_array_equal(evaluate([[10, 6, 12], [12, 5, 11]]), [1, 2])
            np.testing.assert_array_equal(run.call_args.args[0], [12, 5, 11])
        with self.assertRaises(ValueError):
            evaluate([[1, 2]])

    def test_scalar_edit(self):
        project = Project(ROOT / "projects/openfast_volturnus")
        self.assertTrue(callable(project.model))
        field = project.module.field
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inflow.dat"
            path.write_bytes(b"  10  HWindSpeed - 10 m/s\r\n")
            field(path, "HWindSpeed", 12)
            self.assertEqual(path.read_bytes(), b"  12  HWindSpeed - 10 m/s\r\n")
            path.write_bytes(path.read_bytes() * 2)
            with self.assertRaises(ValueError):
                field(path, "HWindSpeed", 13)

    def test_jonswap_and_turbsim(self):
        from projects.openfast_volturnus import model

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sea = root / "sea.dat"
            sea.write_text("0 WaveMod\nDEFAULT WavePkShp\n1 WaveHs\n2 WaveTp\n")
            model.configure_sea(sea, 6, 12)
            self.assertEqual(sea.read_text(), "2 WaveMod\n3.3 WavePkShp\n6 WaveHs\n12 WaveTp\n")
            inflow = root / "inflow.dat"
            inflow.write_text('1 WindType\n"none" FileName_BTS\n')
            folder = root / "autoGSA_wind"
            folder.mkdir()
            keys = "URef PLExp GridWidth GridHeight NumGrid_Y NumGrid_Z TimeStep UsableTime"
            coherence = "SCMod1 SCMod2 SCMod3 InCDec1 InCDec2 InCDec3 CohExp".split()
            (folder / "template.in").write_text(
                '"IECKAI" TurbModel\n' + "".join(f"0 {k}\n" for k in keys.split())
                + "".join(f'"GENERAL" {k}\n' for k in coherence))
            with patch.object(model, "TURBSIM", Path(sys.executable)), patch.object(
                    model.subprocess, "run") as run:
                deck = model.prepare_wind(inflow, 10.125, model.WINDOW, ["uv", "run"], {})
            self.assertIn("NTM", run.call_args.args[0])
            for key in coherence:
                self.assertEqual(model.field(deck, key), "default")
            self.assertEqual(model.field(inflow, "WindType"), "3")
            self.assertEqual(root / model.field(inflow, "FileName_BTS"), deck.with_suffix(".bts"))
            self.assertEqual(model.field(deck, "URef"), "10.125")
            self.assertEqual(model.field(deck, "UsableTime"), "800")
            self.assertEqual(model.field(deck, "NumGrid_Y"), "49")
            self.assertEqual(model.field(deck, "NumGrid_Z"), "49")
            self.assertEqual(model.field(deck, "TimeStep"), "0.05")
            with patch.object(model, "TURBSIM", Path(sys.executable)), patch.object(
                    model.subprocess, "run"):
                deck = model.prepare_wind(inflow, 10, (200, 4000), ["uv", "run"], {}, (25, 0.05))
            self.assertEqual(model.field(deck, "TimeStep"), "0.05")
            self.assertEqual(model.field(deck, "NumGrid_Y"), "25")
            self.assertEqual(model.field(deck, "NumGrid_Z"), "25")
            self.assertEqual(model.field(deck, "UsableTime"), "4000")
            self.assertGreater(float(model.field(deck, "GridWidth")), 300)
            self.assertTrue(0 < 150 - float(model.field(deck, "GridHeight")) / 2 < 15)

    def test_peak_and_invalid_histories(self):
        t = np.array([200., 200.025, 200.05])
        channels = {"Wind1VelX": dict(values=np.array([9., 10., 11.]), unit="m/s"),
                    "TwrBsMyt": dict(values=np.array([2., -5., 3.]), unit="kN-m")}
        self.assertEqual(peak(t, channels, 200, 200.05), 5000.)
        with self.assertRaises(ValueError):
            peak(t, channels, 200, 800)
        with self.assertRaises(ValueError):
            peak(t, {**channels, "Wind1VelX": dict(values=np.ones(3), unit="m/s")}, 200, 200.05)
        channels["TwrBsMyt"]["values"][0] = np.nan
        with self.assertRaises(ValueError):
            peak(t, channels, 200, 200.05)

    def test_active_kriging_case_order_and_partition(self):
        project = Project(ROOT / "projects/openfast_volturnus/ak_gsa")
        evaluate = project.model
        mod = project.module
        validate_settings(mod.AL, project.config["surrogate"])
        self.assertEqual(mod.GRID, (25, 0.05))
        self.assertEqual(mod.WINDOW, (200, 4000))
        with tempfile.TemporaryDirectory() as tmp, patch.object(mod, "CASES", Path(tmp)), patch.object(
                mod, "solve", side_effect=lambda directory, item: item[1][0]):
            for count, name in [(12, "initial"), (20, "holdout"), (1, "adaptive-01"), (1, "adaptive-02")]:
                rows = np.array([[4 + j, 6, 12] for j in range(count)])
                np.testing.assert_array_equal(evaluate(rows), rows[:, 0])
                self.assertTrue((Path(tmp) / name / "inputs.json").is_file())
            with self.assertRaises(ValueError):
                evaluate([[10, 6, 0]])
