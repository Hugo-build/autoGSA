"""Render the archived-design study and check its reconstructed predictions."""
import json
from pathlib import Path
import numpy as np
import render_report
from load_gpr import load_gpr


def publish(directory):
    r = json.loads((directory/"results.json").read_text())
    sur = r["surrogate"]
    m = sur["final_metrics"]
    f = r["fatigue"]
    ranked = sorted(r["sobol"], key=lambda row:-row["st"])
    cv = r["cross_validation"]["candidates"][0]
    notes = dict(run_id=r["run_id"],
        overview=f"Short-term tower-base damage-equivalent moment ranges were calculated from signed OpenFAST histories. The GPR used {m['n_train']} archived training cases and scored R² {m['r2']:.4f} on {sur['test_size']} held-out cases.",
        assumptions=[f"Illustrative Wöhler exponent {f['exponent']} and reference frequency {f['frequency_Hz']} Hz. Residual half cycles included. Fixed seeds and independent uniform wind and wave inputs."],
        implementation=[r["method"],"The design was acquired for peak bending. The learning curve retrospectively refits the selected fatigue model on growing subsets."],
        analysis=["Total effects in descending order with Monte Carlo intervals. " + " · ".join(
                    f"{a['sym']} ST {a['st']:.3f} [{a['stlo']:.3f}, {a['sthi']:.3f}], S1 {a['s1']:.3f}" for a in ranked),
                  f"Interaction share from the first-order sum is {r['interaction_share']['estimate']:.3f}. Maximum estimator difference is {r['estimator_crosscheck']['max_absolute_difference']:.4f}.",
                  f"R² changed from {sur['history'][0]['r2']:.4f} to {m['r2']:.4f}. Training cross-validation RMSE was {cv['rmse']/1e6:.2f} MN·m. Holdout RMSE was {m['rmse']/1e6:.2f} MN·m and MAE was {m['mae']/1e6:.2f} MN·m.",
                  "Recent maximum changes in S1 or ST were "+", ".join(f"{c['max_index_change']:.4f}" for c in r["sobol_checkpoints"][-3:])+"."],
        warnings=["No direct Sobol reference. Intervals cover Monte Carlo error on the fitted surrogate only. The holdout and training design cover different parts of the input space.",
                  "This is a short-term moment range. Lifetime damage requires site exposure, local stress conversion and material fatigue data.",
                  "Archived solver flags include " + ", ".join(r["solver_flags"]) + "."],
        next_actions=["Check additional seeds and the selected structural detail before drawing design conclusions."])
    payload = json.dumps(notes,indent=2,ensure_ascii=False)
    (directory/"notes.json").write_text(payload)
    Path(__file__).with_name("notes.json").write_text(payload)
    render_report.main(["--run",str(directory),"--tests"])
    hold = r["holdout"]
    for folder in (directory,directory.parent/"latest"):
        gp = load_gpr(folder/"report.json")
        np.testing.assert_allclose(gp.predict(hold["X"]), hold["predicted"],rtol=1e-10)
        path = folder/"report.html"
        html = path.read_text().replace("The Kriging surrogate is grown one sample at a time from a discrete candidate pool.",
            "The fatigue GPR is refitted in the acquisition order of the archived peak bending cases.")
        if sur["input_transform"]:
            html = html.replace("unit hypercube by input bounds (lognormal/normal: 0.1–99.9 % quantiles)", "Log U and linear wave inputs scaled to unit bounds")
        rows = [[*(f"{v:.3f}" for v in x),f"{a/1e6:.2f}",f"{b/1e6:.2f}",f"{(b-a)/1e6:+.2f}"]
                for x,a,b in zip(hold["X"],hold["y"],hold["predicted"])]
        table = render_report.table(["U (m/s)","Hs (m)","Tp (s)","Rainflow","GPR","GPR − rainflow"],rows,tuple(range(6)))
        marker = "<h3>Model checks</h3>"
        path.write_text(html.replace(marker,"<h3>Held-out moment ranges and errors (MN·m)</h3>"+table+marker))
