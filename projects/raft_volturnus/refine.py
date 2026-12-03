"""Extend the VolturnUS-S training sets and compare on the original holdout."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import joblib
import numpy as np
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor


CASE = Path(__file__).resolve().parent
ROOT = CASE.parents[1]
sys.path.insert(0, str(ROOT / ".claude/skills/surrogate-gsa/scripts"))

from autogsa import sobol
from autogsa.distributions import sample, to_scaled
from autogsa.project import Project, finite_json
from autogsa.surrogate import GPSurrogate, metrics


QOIS = {
    "bending": "fore_aft_peak_absolute_3sigma_Nm",
    "fatigue": "fore_aft_DEL_dirlik_1Hz_Nm",
}
PRIOR_RUN = "exploratory-20261203"
REFERENCE_RUNS = ROOT / ".claude/skills/surrogate-gsa/examples/raft_volturnus/reference-runs"


def prior_results(study):
    directory = ROOT / "runs" / f"raft_volturnus_{study}"
    path = directory / PRIOR_RUN / "results.json"
    if not path.exists():
        path = REFERENCE_RUNS / directory.name / PRIOR_RUN / "results.json"
    if not path.exists():
        path = directory / "latest" / "results.json"
    result = json.loads(path.read_text())
    if result["run_id"] != PRIOR_RUN or result["status"] != "completed":
        raise ValueError(f"Expected the completed {PRIOR_RUN} run for {study}")
    return result


def sample_design():
    prior = prior_results("bending")
    project = Project(CASE / "bending")
    holdout = sample(project.inputs, prior["surrogate"]["test_size"],
                     prior["seeds"]["test"], "random")
    broad = sample(project.inputs, 32, 617923, "lhs")
    unit = qmc.LatinHypercube(d=3, seed=731945).random(16)
    rated = qmc.scale(unit, [9.5, 4, 7], [12.5, 10, 16])
    return {"holdout": holdout, "full_domain": broad, "rated_transition": rated}


def simulate(samples):
    from model import DEMO_FATIGUE_EXPONENT, evaluate_samples

    return evaluate_samples(samples, DEMO_FATIGUE_EXPONENT)


def collect(path, workers, design=None):
    if design is None:
        design = sample_design()
    dataset = json.loads(path.read_text()) if path.exists() else {}
    pending = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for group, points in design.items():
            rows = dataset.setdefault(group, [{"X": point.tolist(), "outputs": None} for point in points])
            if not np.array_equal(points, [row["X"] for row in rows]):
                raise ValueError(f"Stored sample design differs for {group}")
            missing = [i for i, row in enumerate(rows) if row["outputs"] is None]
            for start in range(0, len(missing), 5):
                indexes = missing[start:start + 5]
                pending[pool.submit(simulate, points[indexes])] = group, indexes
        for future in as_completed(pending):
            group, indexes = pending[future]
            for i, result in zip(indexes, future.result(), strict=True):
                dataset[group][i]["outputs"] = result
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(dataset, indent=2, allow_nan=False) + "\n")
            temporary.replace(path)
            completed = sum(row["outputs"] is not None for rows in dataset.values() for row in rows)
            print(f"Saved {completed} / {sum(map(len, design.values()))} RAFT evaluations", flush=True)


def original_surrogate(project, result, X, y):
    surrogate = GPSurrogate(project.inputs, project.config["surrogate"], project.seed)
    hp = result["surrogate"]["hyperparameters"]
    kernel = surrogate._kernel().set_params(
        k1__k1__constant_value=hp["signal_variance_normalized"],
        k1__k2__length_scale=[hp["length_scales_scaled_units"][sym] for sym in project.syms],
    )
    target = np.log(y) if surrogate.log else y
    surrogate.gp = GaussianProcessRegressor(kernel=kernel, optimizer=None, normalize_y=True)
    surrogate.gp.fit(to_scaled(X, project.inputs), target)
    return surrogate


def validate_and_save(output):
    dataset = json.loads((output / "samples.json").read_text())
    for group, points in sample_design().items():
        rows = dataset[group]
        if not np.array_equal(points, [row["X"] for row in rows]) or any(
            row["outputs"] is None for row in rows
        ):
            raise ValueError(f"Missing or invalid evaluation data for {group}")
    summary = {"prior_run": PRIOR_RUN, "studies": {}}
    for study, key in QOIS.items():
        project = Project(CASE / study)
        prior = prior_results(study)
        train = prior["surrogate"]["training_data"]
        X, y = np.asarray(train["X"]), np.asarray(train["y"])
        X_test = np.asarray([row["X"] for row in dataset["holdout"]])
        y_test = np.asarray([row["outputs"][key] for row in dataset["holdout"]])
        expected_test = sample(project.inputs, prior["surrogate"]["test_size"],
                               prior["seeds"]["test"], "random")
        if not np.array_equal(X_test, expected_test):
            raise ValueError(f"Holdout differs from the original {study} design")
        surrogate = original_surrogate(project, prior, X, y)
        checkpoints = []
        for group in ("original", "full_domain", "rated_transition"):
            if group != "original":
                X = np.vstack([X, [row["X"] for row in dataset[group]]])
                y = np.concatenate([y, [row["outputs"][key] for row in dataset[group]]])
                if len(np.unique(X, axis=0)) != len(X) or len(X) != len(y):
                    raise ValueError(f"Invalid training data for {study}")
                if set(map(tuple, X)) & set(map(tuple, X_test)):
                    raise ValueError("Training and holdout overlap")
                surrogate.fit(X, y)
            checkpoints.append({"stage": group, "n_train": len(y),
                                **metrics(y_test, surrogate.predict(X_test))})
        settings = project.config["sobol"]
        indices = sobol.run(surrogate.predict, project.inputs, settings["base_samples"],
                            project.seed + 1, bootstrap=settings["bootstrap_resamples"],
                            confidence=settings["confidence_level"], estimator=settings["estimator"])
        threshold = project.config["validation"]["min_test_r2"]
        model_file = output / f"{study}.joblib"
        joblib.dump(surrogate, model_file)
        restored = joblib.load(model_file)
        np.testing.assert_allclose(restored.predict(X_test), surrogate.predict(X_test))
        summary["studies"][study] = {
            "response": project.config["response"],
            "input_definition": project.config["inputs"],
            "prior_report_r2": prior["surrogate"]["final_metrics"]["r2"],
            "holdout_cases": len(y_test),
            "checkpoints": checkpoints,
            "minimum_r2": threshold,
            "accuracy_passed": checkpoints[-1]["r2"] >= threshold,
            "hyperparameters": surrogate.hyperparameters(),
            "training_data": {"X": X.tolist(), "y": y.tolist()},
            "holdout_predictions": surrogate.predict(X_test).tolist(),
            "sobol": indices["rows"],
            "interaction_share": indices["interaction_share"],
            "model_file": model_file.name,
        }
    text = json.dumps(finite_json(summary), indent=2, ensure_ascii=False, allow_nan=False)
    (output / "results.json").write_text(text + "\n")


if __name__ == "__main__":
    from render_refinement import render

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fit-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.fit_only:
        collect(args.output / "samples.json", args.workers)
    validate_and_save(args.output)
    render(args.output)
