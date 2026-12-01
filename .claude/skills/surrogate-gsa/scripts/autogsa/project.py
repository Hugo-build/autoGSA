"""Project loading, reference indices and surrogate-vs-reference validation."""
from __future__ import annotations

import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np

from . import sobol
from .distributions import ConfigError, load_inputs


class Project:
    """A GSA project directory: project.json + model.py (+ problem.md, notes.json)."""

    def __init__(self, path):
        self.dir = Path(path).resolve()
        cfg_path = self.dir / "project.json"
        if not cfg_path.is_file():
            raise ConfigError(f"{cfg_path} not found")
        self.config = json.loads(cfg_path.read_text())
        for key in ("name", "inputs", "model", "surrogate", "active_learning", "sobol"):
            if key not in self.config:
                raise ConfigError(f"project.json is missing '{key}'")
        self.name = self.config["name"]
        self.inputs = load_inputs(self.config["inputs"])
        self.syms = [i.sym for i in self.inputs]
        seed = self.config.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ConfigError("'seed' must be a non-negative integer")
        self.seed = seed
        self._model = None

    @property
    def model(self):
        """Vectorised model f(X: (n, d) array in input order) -> (n,) array."""
        if self._model is None:
            spec = self.config["model"]
            path = self.dir / spec.get("module", "model.py")
            mod_spec = importlib.util.spec_from_file_location(f"gsa_model_{self.name}", path)
            mod = importlib.util.module_from_spec(mod_spec)
            mod_spec.loader.exec_module(mod)
            fn = getattr(mod, spec.get("function", "evaluate"))
            self.module = mod
            self._model = fn
        return self._model

    def read_text(self, name, default=""):
        p = self.dir / name
        return p.read_text() if p.is_file() else default

    def read_json(self, name, default=None):
        p = self.dir / name
        return json.loads(p.read_text()) if p.is_file() else default

    # ------------------------------------------------------------------ reference
    def reference(self, compute_if_missing=True, progress=print) -> dict | None:
        ref = self.config.get("reference")
        if not ref or ref.get("type") == "none":
            return None
        if ref["type"] == "analytical":
            rows = ref["indices"]
            if [r["sym"] for r in rows] != self.syms:
                raise ConfigError("reference.indices must list every input in input order")
            return {"type": "analytical", "source": ref.get("source", "closed form"), "rows": rows,
                    "model_evaluations": 0}
        if ref["type"] == "monte_carlo":
            path = self.dir / ref.get("file", "reference.json")
            if path.is_file():
                data = json.loads(path.read_text())
                est = self.config["sobol"].get("estimator", "builtin")
                if (data.get("base_samples") == ref["base_samples"] and data.get("seed") == ref.get("seed", self.seed)
                        and data.get("estimator", "builtin") == est):
                    data["cached"] = True
                    return data
                progress("reference.json settings differ from project.json; recomputing")
            if not compute_if_missing:
                return None
            data = compute_reference(self, progress)
            path.write_text(json.dumps(data, indent=2) + "\n")
            data["cached"] = False
            return data
        raise ConfigError("reference.type must be 'analytical', 'monte_carlo' or 'none'")


def compute_reference(project: Project, progress=print) -> dict:
    ref = project.config["reference"]
    n = int(ref["base_samples"])
    seed = int(ref.get("seed", project.seed))
    progress(f"computing direct Monte Carlo reference: N={n}, evaluations={n * (len(project.inputs) + 2)}")
    t0 = time.time()
    est = project.config["sobol"].get("estimator", "builtin")
    res = sobol.run(project.model, project.inputs, n, seed,
                    bootstrap=int(ref.get("bootstrap_resamples", 200)),
                    confidence=float(project.config["sobol"].get("confidence_level", 0.95)), estimator=est)
    return {"type": "monte_carlo", "estimator": est,
            "source": f"direct model, Saltelli/Jansen pick-freeze on scrambled Sobol QMC ({est} estimator)",
            "seed": seed, "base_samples": n, "model_evaluations": res["evaluations"],
            "rows": res["rows"], "interaction_share": res["interaction_share"],
            "seconds": round(time.time() - t0, 2)}


def compare(rows: list[dict], ref_rows: list[dict], tol: float, tie_tol: float) -> dict:
    """Errors, tolerance and ranking agreement between surrogate and reference indices."""
    per, errs = [], []
    for r, q in zip(rows, ref_rows):
        e1, et = r["s1"] - q["s1"], r["st"] - q["st"]
        inside = None
        if "s1lo" in r and "stlo" in r:
            inside = bool(r["s1lo"] <= q["s1"] <= r["s1hi"] and r["stlo"] <= q["st"] <= r["sthi"])
        per.append({"sym": r["sym"], "s1_error": e1, "st_error": et, "reference_inside_ci": inside})
        errs += [abs(e1), abs(et)]

    def rank_ok(key):
        bad = []
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                dr = ref_rows[i][key] - ref_rows[j][key]
                if abs(dr) <= tie_tol:
                    continue
                if np.sign(rows[i][key] - rows[j][key]) != np.sign(dr):
                    bad.append(f"{rows[i]['sym']}/{rows[j]['sym']}")
        return bad

    bad_st, bad_s1 = rank_ok("st"), rank_ok("s1")
    max_err = max(errs)
    order = lambda rr, k: [x["sym"] for x in sorted(rr, key=lambda x: -x[k])]
    return {"max_absolute_error": max_err, "mean_absolute_error": float(np.mean(errs)),
            "absolute_tolerance": tol, "tie_tolerance": tie_tol,
            "tolerance_passed": bool(max_err <= tol),
            "st_ranking_surrogate": order(rows, "st"), "st_ranking_reference": order(ref_rows, "st"),
            "st_rank_agreement": not bad_st, "st_rank_conflicts": bad_st,
            "s1_rank_agreement": not bad_s1, "s1_rank_conflicts": bad_s1,
            "per_input": per,
            "reference_checks_passed": bool(max_err <= tol and not bad_st)}


def finite_json(obj):
    """Replace NaN/inf with None so output is strict JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: finite_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite_json(v) for v in obj]
    if isinstance(obj, np.generic):
        return finite_json(obj.item())
    return obj
