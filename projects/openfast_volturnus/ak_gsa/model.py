"""Long-record OpenFAST model for the skill's active Kriging runner."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from projects.openfast_volturnus import model as simulator

WINDOW = (200, 4000)
GRID = (25, 0.05)
CONFIG = json.loads((HERE / "project.json").read_text())
AL = CONFIG["active_learning"]
RUN_ID = os.environ.get("OPENFAST_AK_RUN_ID", uuid4().hex)
CASES = ROOT / "runs" / CONFIG["name"] / RUN_ID / "cases"


def model_checks():
    simulator.run_sample((10, 6, 12), window=WINDOW, resolution=GRID, dry_run=True)
    return [{"name": "OpenFAST input and CLI preflight", "passed": True,
             "detail": "Each solve also checks output duration, units, varying wind and finite loads. Review solver warnings separately."}]


def solve(directory, item):
    index, row = item
    case = directory / f"{index:03d}"
    value = simulator.run_sample(tuple(row.tolist()), window=WINDOW, resolution=GRID, case_dir=case)
    log = (case / "openfast/console.log").read_text(errors="replace").lower()
    if "openfast terminated normally" not in log:
        raise RuntimeError(f"Missing normal termination in {case.relative_to(ROOT)}")
    flags = [key for key in ("mach number exceeds", "small angle assumption",
             "large blade deflection", "rosco warning", "invalid output specifier",
             "induction factor") if key in log]
    (case / "warnings.json").write_text(json.dumps(flags, indent=2))
    return value


def evaluate(X):
    rows = np.atleast_2d(np.asarray(X, dtype=float))
    if rows.ndim != 2 or rows.shape[1] != 3 or not np.isfinite(rows).all():
        raise ValueError("Expected finite rows of U, Hs, Tp")
    for column, spec in zip(rows.T, CONFIG["inputs"]):
        bounds = spec["params"]
        if np.any((column < bounds["low"]) | (column > bounds["high"])):
            raise ValueError(f"Outside study bounds for {spec['sym']}")
    CASES.mkdir(parents=True, exist_ok=True)
    if len(rows) == AL["n_init"]:
        directory = CASES / "initial"
    elif len(rows) == AL["test_size"]:
        directory = CASES / "holdout"
    elif len(rows) == 1:
        directory = CASES / f"adaptive-{len(list(CASES.glob('adaptive-*'))) + 1:02d}"
    else:
        raise ValueError("Unexpected batch size from active learning")
    directory.mkdir()
    (directory / "inputs.json").write_text(json.dumps(rows.tolist(), indent=2))
    with ThreadPoolExecutor(max_workers=min(10, len(rows))) as pool:
        return np.array(list(pool.map(partial(solve, directory), enumerate(rows, 1))))
