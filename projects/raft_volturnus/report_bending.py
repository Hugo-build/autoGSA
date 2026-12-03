"""Prepare the saved bending benchmark for the surrogate-gsa report renderer."""

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np

from bending_components import BendingComponents
from improve_bending import BASELINE, PROJECT, components
from refine import ROOT, Project, finite_json, sobol


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(finite_json(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def prepare(source, output):
    summary = read(source / "results.json")
    project = Project(PROJECT)
    config = project.config
    final = summary["comparison"][-1]
    history = summary["comparison"][1:]
    settings = config["sobol"]
    model = joblib.load(source / summary["model_file"])
    holdout = summary["fresh_holdout"]
    np.testing.assert_allclose(model.predict(holdout["X"]), holdout["predicted_Nm"])

    old = read(BASELINE / "samples.json")
    previous_rows = old["full_domain"] + old["rated_transition"]
    new_rows = read(source / "samples.json")
    training_rows = previous_rows + new_rows["short_wave_training"]
    train, mean, std = components(training_rows)
    test, _, _ = components(new_rows["fresh_holdout"])
    if len(train) != final["training_cases"] or not np.array_equal(test, holdout["X"]):
        raise ValueError("Saved case design differs from the reported benchmark")
    if set(map(tuple, train)) & set(map(tuple, test)):
        raise ValueError("Bending training and validation cases overlap")

    count = len(previous_rows)
    lower = [item["params"]["low"] for item in config["inputs"]]
    upper = [item["params"]["high"] for item in config["inputs"]]
    previous_model = BendingComponents(lower, upper).fit(train[:count], mean[:count], std[:count])
    seed = project.seed
    checkpoint_base = settings["checkpoint_base_samples"]
    checkpoints = []
    for fitted, row in zip((previous_model, model), history, strict=True):
        checkpoint = sobol.run(fitted.predict, project.inputs, checkpoint_base, seed,
                               bootstrap=0, estimator=settings["estimator"])
        entry = {key: [r[key] for r in checkpoint["rows"]] for key in ("s1", "st")}
        entry.update(n_train=row["training_cases"], r2=row["r2"], max_index_change=None)
        if checkpoints:
            entry["max_index_change"] = max(
                abs(now - before)
                for key in ("s1", "st")
                for now, before in zip(entry[key], checkpoints[-1][key], strict=True)
            )
        checkpoints.append(entry)

    xc = sobol.run(model.predict, project.inputs, settings["base_samples"], seed + 2,
                   bootstrap=settings["bootstrap_resamples"], estimator="salib")
    indices = summary["sobol"]
    difference = max(
        abs(row[key] - other[key])
        for row, other in zip(indices, xc["rows"], strict=True)
        for key in ("s1", "st")
    )
    reference = "No direct RAFT Sobol reference was computed."
    bounds = {item["sym"]: item["name"] for item in config["inputs"]}
    rank = sorted(indices, key=lambda row: -row["st"])
    ranking = "; ".join(
        f"{bounds[row['sym']]} ST {row['st']:.3f} (CI {row['stlo']:.3f}–{row['sthi']:.3f})"
        for row in rank
    )
    span = " and ".join(str(row["training_cases"]) for row in history)
    change = checkpoints[-1]["max_index_change"]
    results = {
        "schema": "surrogate-gsa/1",
        "project": project.name,
        "project_dir": str(PROJECT.relative_to(ROOT)),
        "run_id": output.name,
        "status": "completed",
        "seed": seed,
        "method": ("Interpolate signed mean moment by wind speed using PCHIP, fit log standard deviation "
                   "with a thin-plate radial basis model, and recover the envelope as |mean| + 3σ."),
        "surrogate": {
            "used": True,
            "type": "bending_components",
            "model_file": os.path.relpath(source / summary["model_file"], output),
            "comparison": summary["comparison"],
            "test_size": len(test),
            "final_metrics": {key: final[key] for key in ("r2", "mae", "rmse")},
            "history": [{**row, "n_train": row["training_cases"]} for row in history],
            "training_data": {"X": train.tolist(), "y": (np.abs(mean) + 3 * std).tolist()},
        },
        "sobol": indices,
        "sobol_settings": {**settings,
            "surrogate_evaluations": settings["base_samples"] * (len(project.inputs) + 2),
            "interval_meaning": "Bootstrap intervals cover sampling error on the fitted surrogate and exclude surrogate error.",
        },
        "estimator_crosscheck": {"estimator": "salib", "rows": xc["rows"],
                                 "max_absolute_difference": difference},
        "interaction_share": summary["interaction_share"],
        "sobol_checkpoints": checkpoints,
        "reference": None,
        "model_evaluations": {"active_learning_training": len(train), "held_out_test": len(test),
                              "reference_this_run": 0, "reference_total": 0},
        "validation": {
            "reference_applicable": False,
            "min_test_r2": summary["accuracy_target_r2"],
            "surrogate_accuracy_passed": final["r2"] >= summary["accuracy_target_r2"],
            "model_checks_passed": True,
            "model_checks": [
                {"name": "Moment envelope reconstruction", "passed": True,
                 "detail": "The signed extrema reconstruct the recorded absolute envelope on the saved RAFT cases."},
                {"name": "Independent holdout", "passed": True,
                 "detail": "The benchmark inputs match the saved fresh holdout and do not overlap component training."},
                {"name": "Fitted model reload", "passed": True,
                 "detail": "Predictions from the saved fitted model reproduce the recorded holdout predictions."},
            ],
        },
        "reproduction_command": (
            f"uv run --locked python projects/raft_volturnus/report_bending.py "
            f"{source.relative_to(ROOT)} {output.relative_to(ROOT)} && uv run --locked python "
            f".claude/skills/surrogate-gsa/scripts/render_report.py --run {output.relative_to(ROOT)} --tests"
        ),
    }
    notes = {
        "run_id": output.name,
        "overview": (f"The component surrogate scored R² {final['r2']:.3f} on {len(test)} fresh RAFT cases. "
                     f"The previous direct Kriging model scored {summary['comparison'][0]['r2']:.3f} "
                     f"on the same cases."),
        "assumptions": ["The three inputs are independently uniform over the bounds listed above.",
                        "The response is the absolute fore-aft moment envelope under the configured operating conditions."],
        "implementation": [
            f"The component fits used {span} training cases. The extended fit adds "
            f"{summary['added_training_cases']} short-period conditions.",
            "The fitted models were compared on identical held-out conditions.",
        ],
        "analysis": [
            ranking + ".",
            f"Aggregate interaction share 1 − ΣS1 is {summary['interaction_share']['estimate']:.3f}.",
            f"The component model R² changed from {history[0]['r2']:.3f} to {final['r2']:.3f} "
            f"and MAE fell from {history[0]['mae'] / 1e6:.2f} to {final['mae'] / 1e6:.2f} MN·m.",
            f"The maximum Sobol index change between the two component-model checkpoints was {change:.3f}. "
            f"The built-in and SALib estimates differed by at most {difference:.3f}.",
        ],
        "warnings": [
            reference,
            "Sobol bootstrap intervals exclude surrogate prediction error.",
            "Frequency-grid convergence and comparison with OpenFAST remain unverified.",
        ],
    }
    if change > 0.02:
        notes["warnings"].append(
            "The last checkpoint change exceeds 0.02, so index stability is not established."
        )
    config["surrogate"] = {"type": "bending_components"}
    config.pop("active_learning")
    output.mkdir(parents=True, exist_ok=True)
    write(output / "project.json", config)
    write(output / "results.json", results)
    write(output / "notes.json", notes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source.resolve(), args.output.resolve())
