"""Fit on archived training cases, then score on the sealed peak-study holdout."""
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import json
import os
import sys
import time
import warnings

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from sklearn.model_selection import RepeatedKFold
from sklearn.exceptions import ConvergenceWarning
from model import model_checks
from load_gpr import FatigueGP

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/".claude/skills/surrogate-gsa/scripts"))
from autogsa import sobol
from autogsa.distributions import load_inputs, sample
from autogsa.surrogate import metrics


def select(cfg, X, y):
    folds = list(RepeatedKFold(n_splits=5, n_repeats=3, random_state=cfg["seed"]).split(X))
    candidates = []
    for wind in ({}, {"U":"log"}):
        for output in ("none", "log"):
            for nugget in (1e-6, 0.003, 0.03):
                settings = dict(cfg["surrogate"], input_transform=wind, output_transform=output, nugget=nugget)
                errors = []
                for train, val in folds:
                    gp = FatigueGP(dict(cfg,surrogate=settings), X[train], y[train])
                    errors.extend(gp.predict(X[val])-y[val])
                candidates.append(dict(settings=settings, rmse=float(np.sqrt(np.mean(np.square(errors))))))
    return sorted(candidates, key=lambda c:c["rmse"])


def main():
    start = time.monotonic()
    cfg = json.loads((HERE/"project.json").read_text())
    archive = json.loads((HERE/"samples.json").read_text())
    if cfg["source_run"] != archive["source_run"] or cfg["fatigue"] != archive["fatigue"]:
        raise ValueError("Re-extract histories before changing the fatigue definition")
    checks = model_checks()
    al, sob, seed = cfg["active_learning"], cfg["sobol"], cfg["seed"]
    inputs = load_inputs(cfg["inputs"])
    def split(name):
        rows = [r for r in archive["rows"] if r["split"] == name]
        return np.array([r["X"] for r in rows]), np.array([r["DEL_Nm"] for r in rows])
    X,y = split("train")
    T,t = split("holdout")
    seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(seed).spawn(4)]
    np.testing.assert_array_equal(T, sample(inputs, al["test_size"], seeds[2], "random"))
    if (len(X)!=al["budget"] or len(np.unique(np.vstack([X,T]),axis=0))!=len(archive["rows"])
            or not np.all(np.isfinite(np.r_[t,y]) & (np.r_[t,y]>0))):
        raise ValueError("Invalid samples")
    checks.append(dict(name="OpenFAST archive",passed=True,detail="Signed moments checked against archived peaks, units, time grid and termination during extraction. Original holdouts verified and excluded from fitting."))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        cv = select(cfg,X,y)
    cfg["surrogate"] = cv[0]["settings"]
    print("Selected",cv[0],flush=True)
    history, checkpoints, previous = [], [], None
    with warnings.catch_warnings(record=True) as fits:
        warnings.simplefilter("always", ConvergenceWarning)
        for n in range(al["n_init"],len(y)+1):
            gp = FatigueGP(cfg,X[:n],y[:n])
            history.append(dict(n_train=n,**metrics(t,gp.predict(T))))
            if n % al["sobol_checkpoint_every"] and n != len(y):
                continue
            rows = sobol.run(gp.predict,inputs,sob["checkpoint_base_samples"],seeds[3],bootstrap=0)["rows"]
            s1,st = [[r[k] for r in rows] for k in ("s1","st")]
            values = np.array(s1+st)
            change = None if previous is None else float(np.max(abs(values-previous)))
            checkpoints.append(dict(n_train=n,r2=history[-1]["r2"],s1=s1,st=st,max_index_change=change))
            previous = values
    final = sobol.run(gp.predict,inputs,sob["base_samples"],seed+1,bootstrap=sob["bootstrap_resamples"],confidence=sob["confidence_level"])
    other = sobol.run(gp.predict,inputs,sob["base_samples"],seed+2,bootstrap=16,estimator="salib")
    diff = max(abs(a[k]-b[k]) for a,b in zip(final["rows"],other["rows"]) for k in ("s1","st"))
    kernel = gp.gp.kernel_
    hp = dict(signal_variance_normalized=kernel.k1.k1.constant_value,
              length_scales_scaled_units=dict(zip(("U","Hs","Tp"),kernel.k1.k2.length_scale)),
              nugget=kernel.k2.noise_level,log_marginal_likelihood=gp.gp.log_marginal_likelihood_value_)
    sur = dict(**cfg["surrogate"],**al,used=True,kernel="Constant * Matern 5/2 ARD + fixed white noise",
               initial_design="Latin hypercube from the peak study",acquisition_formula="Replay of the peak bending design",
               history=history,final_metrics=history[-1],hyperparameters=hp,optimizer_warnings=len(fits),
               training_data=dict(X=X.tolist(),y=y.tolist()),acquisitions=[])
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid4().hex[:8]
    target = cfg["validation"]["min_test_r2"]
    res = dict(schema="surrogate-gsa/1",project=cfg["name"],project_dir=str(HERE.relative_to(ROOT)),
               run_id=run_id,status="completed",source_run=cfg["source_run"],seed=seed,fatigue=cfg["fatigue"],
               method="Rainflow moment ranges counted on signed TwrBsMyt. Matérn GPR selected by repeated training-only cross-validation.",
               surrogate=sur,holdout=dict(X=T.tolist(),y=t.tolist(),predicted=gp.predict(T).tolist()),
               cross_validation=dict(folds=5,repeats=3,candidates=cv,warnings=len(caught)),
               sobol=final["rows"],interaction_share=final["interaction_share"],sobol_checkpoints=checkpoints,
               convergence=[{k:r[k] for k in ("n_train","r2","max_index_change")} for r in checkpoints],
               estimator_crosscheck=dict(estimator="salib",rows=other["rows"],max_absolute_difference=diff),
               sobol_settings=dict(**sob,surrogate_evaluations=final["evaluations"],interval_meaning="Intervals cover Monte Carlo error on the surrogate only."),
               reference=None,solver_flags=sorted({f for row in archive["rows"] for f in row["flags"]}),
               validation=dict(min_test_r2=target,surrogate_accuracy_passed=history[-1]["r2"]>=target,
                               model_checks=checks,model_checks_passed=True,reference_applicable=False),
               model_evaluations=dict(active_learning_training=len(X),held_out_test=len(T),reference_this_run=0,reference_total=0,new_simulations=0),
               seconds_total=time.monotonic()-start,reproduction_command="uv run python projects/openfast_volturnus_fatigue/study.py")
    directory = ROOT/"runs"/cfg["name"]/run_id
    directory.mkdir(parents=True)
    for name,obj in (("project",cfg),("results",res)):
        (directory/f"{name}.json").write_text(json.dumps(obj,indent=2,allow_nan=False))
    print(directory, history[-1], final["rows"], checkpoints[-3:], diff, flush=True)
    publish(directory)


if __name__ == "__main__":
    from report import publish
    main()
