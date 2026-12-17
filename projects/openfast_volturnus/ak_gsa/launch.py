"""Launch from the repository root. The default only checks the deck and design."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
from uuid import uuid4

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / ".claude/skills/surrogate-gsa/scripts"))
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["GFORTRAN_UNBUFFERED_PRECONNECTED"] = "y"

import numpy as np
from autogsa.project import Project
from autogsa.surrogate import validate_settings
from autogsa.distributions import sample
import run_gsa
import render_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Start the expensive simulator campaign")
    args = parser.parse_args()
    project = Project(HERE)
    al = project.config["active_learning"]
    validate_settings(al, project.config["surrogate"])
    if not args.run:
        assert callable(project.model)
        project.module.model_checks()
        seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(project.seed).spawn(4)]
        initial = sample(project.inputs, al["n_init"], seeds[0], "lhs")
        holdout = sample(project.inputs, al["test_size"], seeds[2], "random")
        if len(np.unique(np.vstack([initial, holdout]), axis=0)) != len(initial) + len(holdout):
            raise ValueError("Duplicate initial or holdout points")
        print(f"Initial design: {len(initial)}. Independent holdout: {len(holdout)}. "
              f"Sequential additions: {al['budget'] - len(initial)}.")
        return 0
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{stamp}-{uuid4().hex[:8]}"
    os.environ["OPENFAST_AK_RUN_ID"] = run_id
    directory = ROOT / "runs" / project.name / run_id
    print(directory.relative_to(ROOT), flush=True)
    status = run_gsa.main(["--project", str(HERE), "--run-id", run_id])
    if status:
        return status
    shutil.copy2(HERE / "project.json", directory / "project.json")
    return render_report.main(["--run", str(directory), "--tests"])


if __name__ == "__main__":
    raise SystemExit(main())
