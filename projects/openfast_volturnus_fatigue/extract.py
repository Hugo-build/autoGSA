"""Postprocess previously completed OpenFAST runs with the mcFAST reader."""
import json
from pathlib import Path
import sys

import numpy as np
from mcfast.results import read_results
from model import equivalent_range, model_checks

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from projects.openfast_volturnus.read_peak import peak


def read(path):
    return json.loads(path.read_text())


def extract():
    model_checks()
    cfg = read(HERE/"project.json")
    fatigue = cfg["fatigue"]
    base = ROOT/"runs/openfast_volturnus_ak"
    run = base/cfg["source_run"]
    source = read(run/"results.json")
    data = source["surrogate"]["training_data"]
    folders = []
    while (run/"plan.json").exists():
        folders.append(run/"cases/batch")
        run = base/read(run/"plan.json")["parent"]
    cases = run/"cases"
    folders = [cases/"initial", *sorted(cases.glob("adaptive-*")), *reversed(folders), cases/"holdout"]
    rows = []
    for folder in folders:
        for i, x in enumerate(read(folder/"inputs.json"), 1):
            case = folder/f"{i:03d}"
            directory = case/"openfast"
            record = read(directory/"results.json")
            np.testing.assert_array_equal(x, [record[k] for k in ("U","Hs","Tp")])
            np.testing.assert_array_equal(record["window_s"], fatigue["window_s"])
            if "openfast terminated normally" not in (directory/"console.log").read_text(errors="replace").lower():
                raise ValueError(case)
            _, times, channels = read_results(directory, record["source"])
            start, end = fatigue["window_s"]
            observed = peak(times, channels, start, end)
            np.testing.assert_allclose(observed, record["peak_Nm"], rtol=1e-10)
            if folder.name != "holdout":
                np.testing.assert_array_equal(x, data["X"][len(rows)])
                np.testing.assert_allclose(observed, data["y"][len(rows)], rtol=1e-10)
            moment = channels["TwrBsMyt"]["values"] * 1000.
            value = equivalent_range(moment, end-start, fatigue["exponent"], fatigue["frequency_Hz"])
            if not 0 < value < np.inf:
                raise ValueError(case)
            rows.append(dict(case=str(case.relative_to(ROOT)), X=x, DEL_Nm=value,
                             split="holdout" if folder.name=="holdout" else "train",
                             flags=read(case/"warnings.json")))
    print(json.dumps(dict(source_run=source["run_id"], fatigue=fatigue, rows=rows), allow_nan=False))


if __name__ == "__main__":
    extract()
