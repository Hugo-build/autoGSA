"""Verify the saved OpenFAST predictor and Sobol estimates without running a solver."""
import json
from pathlib import Path
import sys

import numpy as np

from load_gpr import DEFAULT_REPORT, load_gpr

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from autogsa import sobol
from autogsa.distributions import load_inputs
from autogsa.surrogate import metrics


def main():
    folder = DEFAULT_REPORT.parent
    results = json.loads((folder / "results.json").read_text())
    config = json.loads((folder / "project.json").read_text())
    test = json.loads((folder / "holdout.json").read_text())
    model = load_gpr(folder / "results.json")
    sur = results["surrogate"]
    if config != json.loads(DEFAULT_REPORT.read_text())["config"]:
        raise ValueError("Archived configuration differs from the report")
    train = sur["training_data"]["X"]
    if (len(test["X"]) != sur["test_size"] or len(test["y"]) != len(test["X"])
            or test["columns"] != [i["sym"] for i in config["inputs"]]
            or len(set(map(tuple, train + test["X"]))) != len(train) + len(test["X"])):
        raise ValueError("Check training and holdout membership")
    scores = metrics(np.asarray(test["y"]), model.predict(test["X"]))
    for k, value in scores.items():
        np.testing.assert_allclose(value, sur["final_metrics"][k], rtol=1e-9)
    settings = results["sobol_settings"]
    replay = sobol.run(model.predict, load_inputs(config["inputs"]), settings["base_samples"],
                       results["seed"] + 1, bootstrap=0, estimator=settings["estimator"])
    for key in ("s1", "st"):
        np.testing.assert_allclose([row[key] for row in replay["rows"]],
                                   [row[key] for row in results["sobol"]], atol=1e-9, rtol=0)
    print(f"{model.run_id} verified held-out R² {scores['r2']:.6f}, MAE, RMSE, S1 and ST")


if __name__ == "__main__":
    main()
