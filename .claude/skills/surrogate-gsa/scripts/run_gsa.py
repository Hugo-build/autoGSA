#!/usr/bin/env python3
"""Run an active-learning surrogate GSA study for one project directory.

    python .claude/skills/surrogate-gsa/scripts/run_gsa.py --project <project dir> [--runs-root runs]

Writes runs/<project name>/<run id>/results.json and prints a short summary.
Then write <project>/notes.json (interpretation) and run render_report.py.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
import traceback
import os
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from autogsa import sobol  # noqa: E402
from autogsa.project import Project, compare, finite_json  # noqa: E402
from autogsa.surrogate import run_active_learning  # noqa: E402

ACQ_TEXT = {
    "max_variance": "maximum posterior standard deviation, alpha = sigma(x)",
    "variance_distance": "variance-impact-distance, alpha = [sigma^2 + 2|mu - mean(mu)| sigma] d(x, X)",
    "log_amplitude": "log-space uncertainty with amplitude emphasis, alpha = sigma_log (1 + beta [z]_+)",
}


def portable(path) -> str:
    """Path relative to the working directory when inside it (keeps results machine-independent)."""
    p = Path(path).resolve()
    try:
        return p.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return os.fspath(p)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True, help="project directory containing project.json and model.py")
    ap.add_argument("--runs-root", default="runs", help="root folder for run outputs (default: ./runs)")
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args(argv)

    t_start = time.time()
    proj = Project(args.project)
    run_id = args.run_id or (dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8])
    out_dir = Path(args.runs_root).resolve() / proj.name / run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    status_path = out_dir / "results.json"
    cfg = proj.config
    al, sur_cfg, sob = cfg["active_learning"], cfg["surrogate"], cfg["sobol"]
    print(f"[{proj.name}] run {run_id}")

    try:
        model = proj.model
        checks = proj.module.model_checks() if hasattr(proj.module, "model_checks") else []

        print("reference indices ...")
        ref = proj.reference(progress=print)

        print(f"active learning: n_init={al['n_init']} budget={al['budget']} acquisition={al['acquisition']}")
        rec = run_active_learning(model, proj.inputs, al, sur_cfg, sob, proj.seed)
        sur = rec["surrogate"]

        print("final Sobol analysis on surrogate ...")
        n_final = int(sob.get("base_samples", 8192))
        est = sob.get("estimator", "builtin")
        if est not in sobol.ESTIMATORS:
            raise ValueError(f"sobol.estimator must be one of {sobol.ESTIMATORS}")
        final = sobol.run(sur.predict, proj.inputs, n_final, seed=proj.seed + 1,
                          bootstrap=int(sob.get("bootstrap_resamples", 200)),
                          confidence=float(sob.get("confidence_level", 0.95)), estimator=est)
        other = "salib" if est == "builtin" else "builtin"
        xc = sobol.run(sur.predict, proj.inputs, n_final, seed=proj.seed + 2, bootstrap=0 if other == "builtin" else 1,
                       estimator=other)
        crosscheck = {"estimator": other, "rows": [{"sym": r["sym"], "s1": r["s1"], "st": r["st"]} for r in xc["rows"]],
                      "max_absolute_difference": float(max(max(abs(a["s1"] - b["s1"]), abs(a["st"] - b["st"]))
                                                           for a, b in zip(final["rows"], xc["rows"])))}

        val_cfg = cfg.get("validation", {})
        validation = {"reference_applicable": ref is not None,
                      "model_checks": checks,
                      "model_checks_passed": all(c["passed"] for c in checks) if checks else None}
        if ref is not None:
            validation.update(compare(final["rows"], ref["rows"],
                                      float(val_cfg.get("index_absolute_tolerance", 0.1)),
                                      float(val_cfg.get("tie_tolerance", 0.02))))
        min_r2 = val_cfg.get("min_test_r2")
        fm = rec["final_metrics"]
        validation["min_test_r2"] = min_r2
        validation["surrogate_accuracy_passed"] = None if min_r2 is None else bool(fm["r2"] >= min_r2)

        conv = [{"n_train": c["n_train"], "r2": c["r2"], "max_index_change": c["max_index_change"]}
                for c in rec["checkpoints"]]
        hp = sur.hyperparameters()
        results = {
            "schema": "surrogate-gsa/1",
            "project": proj.name,
            "project_dir": portable(proj.dir),
            "run_id": run_id,
            "status": "completed",
            "method": ("Gaussian-process (Kriging) surrogate, constant x Matern-5/2 ARD kernel + fixed nugget, "
                       "unit-hypercube input scaling, standardised outputs"
                       + (" on log(y)" if sur_cfg.get("output_transform") == "log" else "")
                       + f"; pool-based active learning ({ACQ_TEXT[al['acquisition']]}); "
                       "Sobol S1 (Saltelli 2010) and ST (Jansen) on the surrogate mean with a scrambled Sobol QMC "
                       "pick-freeze design ("
                       + ("built-in estimator, paired-row percentile bootstrap" if est == "builtin"
                          else "SALib sobol sample/analyze, bootstrap half-width intervals")
                       + "; cross-checked with the " + other + " estimator); no clipping."),
            "seed": proj.seed,
            "seeds": rec["seeds"],
            "surrogate": {
                "used": True, "type": "gpr", "kernel": "ConstantKernel * Matern(nu=2.5, ARD) + WhiteKernel(fixed)",
                "output_transform": sur_cfg.get("output_transform", "none"),
                "acquisition": al["acquisition"], "acquisition_formula": ACQ_TEXT[al["acquisition"]],
                "acquisition_params": al.get("acquisition_params", {}),
                "n_init": al["n_init"], "initial_design": "Latin hypercube", "budget": al["budget"],
                "pool_size": al["pool_size"], "test_size": al["test_size"],
                "sobol_checkpoint_every": al["sobol_checkpoint_every"],
                "n_restarts": int(sur_cfg.get("n_restarts", 3)), "nugget": sur_cfg.get("nugget", 1e-6),
                "final_metrics": fm, "hyperparameters": hp, "optimizer_warnings": rec["fit_warnings"],
                "history": rec["history"], "acquisitions": rec["acquisitions"],
                "training_data": {"X": rec["X_train"].tolist(), "y": rec["y_train"].tolist()},
                "seconds": round(rec["seconds"], 2),
            },
            "sobol": final["rows"],
            "estimator_crosscheck": crosscheck,
            "sobol_settings": {"estimator": est, "base_samples": n_final, "surrogate_evaluations": final["evaluations"],
                               "checkpoint_base_samples": int(sob.get("checkpoint_base_samples", 2048)),
                               "bootstrap_resamples": final["bootstrap_resamples"],
                               "confidence_level": final["confidence_level"],
                               "interval_meaning": "Monte Carlo estimation uncertainty of the surrogate's indices only; "
                                                   "surrogate approximation error is not included."},
            "interaction_share": final["interaction_share"],
            "sobol_checkpoints": rec["checkpoints"],
            "convergence": conv,
            "reference": ref,
            "model_evaluations": {
                "active_learning_training": rec["model_evaluations"]["training"],
                "held_out_test": rec["model_evaluations"]["held_out_test"],
                "reference_this_run": 0 if (ref is None or ref.get("cached", True)) else ref["model_evaluations"],
                "reference_total": 0 if ref is None else ref["model_evaluations"],
            },
            "validation": validation,
            "seconds_total": round(time.time() - t_start, 2),
        }
    except Exception as exc:  # failed runs record the error and no scientific results
        status_path.write_text(json.dumps({"schema": "surrogate-gsa/1", "project": proj.name,
                                           "project_dir": portable(proj.dir), "run_id": run_id, "status": "failed",
                                           "error": f"{type(exc).__name__}: {exc}",
                                           "traceback": traceback.format_exc()}, indent=2) + "\n")
        print(f"FAILED: {exc}", file=sys.stderr)
        print(f"wrote {status_path}")
        return 1

    status_path.write_text(json.dumps(finite_json(results), indent=2) + "\n")
    print("\nInput  S1(sur)  ST(sur)" + ("   S1(ref)  ST(ref)" if ref else ""))
    for i, r in enumerate(results["sobol"]):
        line = f"{r['sym']:<6} {r['s1']:8.4f} {r['st']:8.4f}"
        if ref:
            line += f"  {ref['rows'][i]['s1']:8.4f} {ref['rows'][i]['st']:8.4f}"
        print(line)
    print(f"test R2={fm['r2']:.4f} MAE={fm['mae']:.4g} RMSE={fm['rmse']:.4g}")
    if ref:
        print(f"max |error|={validation['max_absolute_error']:.4f} (tol {validation['absolute_tolerance']}), "
              f"ST ranking agrees: {validation['st_rank_agreement']}")
    print(f"wrote {status_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
