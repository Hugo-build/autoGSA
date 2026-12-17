"""Validate cached OpenFAST data and publish a fresh immutable AK checkpoint."""
from pathlib import Path
import sys
import time
from extend import (HERE, ROOT, PROJECT, SOURCE, BASE, COUNT, fit, training, read,
                    np, json, sample, datetime, timezone, uuid4)
from autogsa import sobol
from autogsa.surrogate import metrics
import render_report


def cases(folder):
    rows = np.array(read(folder / "inputs.json"))
    peaks, flags = [], set()
    for i, row in enumerate(rows, 1):
        case = folder / f"{i:03d}"
        result = read(case / "openfast/results.json")
        np.testing.assert_array_equal(row, [result[k] for k in PROJECT.syms])
        np.testing.assert_array_equal(result["window_s"], [200, 4000])
        log = (case / "openfast/console.log").read_text(errors="replace").lower()
        if "openfast terminated normally" not in log or not 0 < result["peak_Nm"] < np.inf:
            raise ValueError(case)
        peaks.append(result["peak_Nm"])
        flags.update(read(case / "warnings.json"))
    return rows, np.array(peaks), flags


def assess(run, batch=True):
    start = time.monotonic()
    old = read(SOURCE / "results.json")
    X, y = training()
    n0 = len(y)
    test, truth, flags = cases(SOURCE / "cases/holdout")
    np.testing.assert_array_equal(test, sample(PROJECT.inputs, old["surrogate"]["test_size"],
                                               old["seeds"]["test"], "random"))
    offset = 0
    for folder in [SOURCE / "cases/initial", *sorted(SOURCE.glob("cases/adaptive-*"))]:
        rows, peaks, warnings = cases(folder)
        flags.update(warnings)
        np.testing.assert_array_equal(rows, X[offset:offset+len(rows)])
        np.testing.assert_array_equal(peaks, y[offset:offset+len(rows)])
        offset += len(rows)
    if offset != n0:
        raise ValueError("Incomplete training archive")
    gains = []
    parent = SOURCE
    pool_seed = PROJECT.seed + 3
    checkpoints = {n0}
    if batch:
        plan = read(run / "plan.json")
        parent = BASE / plan["parent"]
        pool_seed = plan.get("pool_seed", pool_seed)
        chain = []
        ancestor = parent
        while ancestor != SOURCE:
            if ancestor in chain or ancestor.parent != BASE:
                raise ValueError("Invalid checkpoint ancestry")
            chain.append(ancestor)
            ancestor = BASE / read(ancestor / "results.json")["parent"]
        for archive in reversed(chain):
            if (archive / "plan.json").exists():
                rows, peaks, warnings = cases(archive / "cases/batch")
                flags.update(warnings)
                X, y = np.vstack((X, rows)), np.r_[y, peaks]
            saved_x, saved_y = training(archive)
            np.testing.assert_array_equal(X, saved_x)
            np.testing.assert_array_equal(y, saved_y)
            checkpoints.add(len(y))
        n0 = len(y)
        old = read(parent / "results.json")
        rows, peaks, warnings = cases(run / "cases/batch")
        flags.update(warnings)
        gains = plan["gains"]
        if len(rows) != plan.get("count", COUNT) or len(gains) != len(rows):
            raise ValueError("Incomplete batch")
        X, y = np.vstack((X, rows)), np.r_[y, peaks]
    if len(np.unique(np.vstack((X, test)), axis=0)) != len(y)+len(test):
        raise ValueError("Duplicate training or holdout point")
    if batch and "pool_seed" in plan:
        from extend import design
        expected, scores, pool_seed_check = design(parent, len(gains))
        np.testing.assert_array_equal(expected, X[n0:])
        np.testing.assert_allclose(scores, gains)
        if pool_seed != pool_seed_check:
            raise ValueError("Candidate pool seed mismatch")

    cfg = read(SOURCE / "project.json")
    al = cfg["active_learning"]
    al.update(budget=len(y), acquisition="batch_ivr" if batch else "log_amplitude")
    cfg["surrogate"].update(nugget=0.03, input_transform={"U": "log"})
    settings = cfg["sobol"]
    seed = PROJECT.seed
    history, checks = [], []
    prev = None
    warnings = 0
    for n in range(al["n_init"], len(y)+1):
        gp = fit(X[:n], y[:n])
        warnings += gp.warnings
        history.append(dict(n_train=n, **metrics(truth, gp.predict(test))))
        if n == n0 and parent != SOURCE:
            np.testing.assert_allclose(history[-1]["r2"], old["surrogate"]["final_metrics"]["r2"])
        if n % al["sobol_checkpoint_every"] and n not in checkpoints and n != len(y):
            continue
        rows = sobol.run(gp.predict, PROJECT.inputs, settings["checkpoint_base_samples"],
                         old["seeds"]["sobol_checkpoint"], bootstrap=0)["rows"]
        s1, st = [[r[k] for r in rows] for k in ("s1", "st")]
        values = np.array(s1+st)
        delta = None if prev is None else float(np.max(abs(values-prev)))
        checks.append(dict(n_train=n, r2=history[-1]["r2"], s1=s1, st=st, max_index_change=delta))
        prev = values
    final = sobol.run(gp.predict, PROJECT.inputs, settings["base_samples"], seed+1,
                      bootstrap=settings["bootstrap_resamples"], confidence=settings["confidence_level"])
    cross = sobol.run(gp.predict, PROJECT.inputs, settings["base_samples"], seed+2,
                      bootstrap=16, estimator="salib")
    diff = max(abs(a[k]-b[k]) for a,b in zip(final["rows"], cross["rows"]) for k in ("s1","st"))
    threshold = cfg["validation"]["min_test_r2"]
    method = "Log peak Kriging with log wind speed and linear wave inputs scaled to unit bounds. " \
             "The original design is replayed in acquisition order."
    if batch:
        method += " Each extension batch uses greedy integrated variance reduction on the preceding fit."
    acq = "Original log-amplitude design" + (" followed by batch integrated variance reduction" if batch else "")
    sur = dict(**al, type="gpr", used=True, kernel=old["surrogate"]["kernel"],
               output_transform="log", nugget=gp.cfg["nugget"], n_restarts=gp.cfg["n_restarts"],
               initial_design="Latin hypercube", acquisition_formula=acq,
               hyperparameters=gp.hyperparameters(), optimizer_warnings=warnings,
               history=history, final_metrics=history[-1], training_data=dict(X=X.tolist(), y=y.tolist()),
               acquisitions=old["surrogate"]["acquisitions"] +
               [dict(n_train=n0+i, score=v) for i,v in enumerate(gains,1)])
    res = dict(schema=old["schema"], project=PROJECT.name, project_dir=str(HERE.relative_to(ROOT)),
               run_id=run.name, status="completed", method=method, seed=seed,
               seeds=dict(old["seeds"], batch_pool=pool_seed), parent=parent.name,
               baseline=old["surrogate"]["final_metrics"], surrogate=sur, sobol=final["rows"],
               sobol_settings=old["sobol_settings"], interaction_share=final["interaction_share"],
               estimator_crosscheck=dict(estimator="salib", rows=[{k:a[k] for k in ("sym","s1","st")} for a in cross["rows"]], max_absolute_difference=diff),
               sobol_checkpoints=checks, convergence=[{k:c[k] for k in ("n_train","r2","max_index_change")} for c in checks],
               reference=None, solver_flags=sorted(flags),
               model_evaluations=dict(old["model_evaluations"], active_learning_training=len(y),
                                      new_cases=len(y)-n0, reused_training=n0),
               validation=dict(reference_applicable=False, model_checks_passed=True,
                               model_checks=[dict(name="Case inputs, window, peaks, termination and holdout separation",passed=True,detail="Checked against archived OpenFAST cases.")],
                               min_test_r2=threshold, surrogate_accuracy_passed=history[-1]["r2"]>=threshold),
               seconds_total=round(time.monotonic()-start, 2),
               reproduction_command=f"uv run python {HERE.relative_to(ROOT)}/assess.py " +
               (str(run.relative_to(ROOT)) if batch else "--refit"))
    if batch and len(gains) > 1 and np.ptp(y[n0:]) > 0:
        res["prior_fit_on_acquired_batch"] = metrics(y[n0:], fit(X[:n0], y[:n0]).predict(X[n0:]))
    payload = json.dumps(res, indent=2, allow_nan=False)
    with (run / "results.json").open("x") as f:
        f.write(payload)
    (run / "project.json").write_text(json.dumps(cfg, indent=2))
    publish(run)


def publish(run):
    r = read(run / "results.json")
    s = r["surrogate"]
    base = r["baseline"]
    refit = next(h for h in s["history"] if h["n_train"] == base["n_train"])
    ranked = sorted(r["sobol"], key=lambda a:-a["st"])
    notes = dict(run_id=run.name, overview=r["method"],
        assumptions=["The independent uniform inputs and fixed wind and wave seeds are unchanged. The original holdouts were excluded from fitting and batch selection."],
        analysis=[f"Previous checkpoint R² {base['r2']:.4f} with {base['n_train']} training cases. Replay with the current settings gives R² {refit['r2']:.4f}. Final R² {s['final_metrics']['r2']:.4f} with {s['final_metrics']['n_train']} cases.",
                  "Total effects for peak absolute tower-base bending in descending point estimates. " +
                  ", ".join(f"{a['sym']} ST {a['st']:.3f} [{a['stlo']:.3f}, {a['sthi']:.3f}], S1 {a['s1']:.3f}" for a in ranked),
                  f"Interaction share from the first-order sum is {r['interaction_share']['estimate']:.3f}. Maximum estimator difference is {r['estimator_crosscheck']['max_absolute_difference']:.4f}.",
                  "Recent maximum index changes are " + ", ".join(f"{c['max_index_change']:.4f}" for c in r["sobol_checkpoints"][-3:]) + ". Convergence remains unverified."],
        warnings=["No direct reference. Bootstrap intervals cover Monte Carlo error on the surrogate only. Repeated use of the same validation set limits generalization claims.",
                  "Solver warnings include " + ", ".join(r["solver_flags"]) + ". Review before design use."],
        implementation=["History uses refits on prefixes of the design. Timing covers assessment only."])
    (run / "notes.json").write_text(json.dumps(notes, indent=2))
    render_report.main(["--run", str(run), "--tests"])
    for folder in (run, BASE / "latest"):
        path = folder / "report.html"
        html = path.read_text().replace("unit hypercube by input bounds (lognormal/normal: 0.1–99.9 % quantiles)", "Log U and linear Hs, Tp scaled to unit bounds")
        html = html.replace("The Kriging surrogate is grown one sample at a time from a discrete candidate pool.", "The Kriging surrogate is refitted on successive prefixes of the saved design.")
        path.write_text(html)
    print(s["final_metrics"])


if __name__ == "__main__":
    arg = sys.argv[1]
    run = BASE / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
    run.mkdir()
    if arg != "--refit":
        import shutil
        source = Path(arg).resolve()
        shutil.copy2(source / "plan.json", run)
        shutil.copytree(source / "cases/batch", run / "cases/batch", ignore=shutil.ignore_patterns("*.bts","*.outb","tmp*"))
    assess(run, batch=arg != "--refit")
