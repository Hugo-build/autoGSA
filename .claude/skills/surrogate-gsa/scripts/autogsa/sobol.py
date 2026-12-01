"""Variance-based Sobol indices with pick-freeze (Saltelli) designs.

Design: one scrambled Sobol QMC sequence of dimension 2d gives the A and B
matrices (N x d each). AB_i equals A with column i taken from B.
Total evaluations: N * (d + 2).

Estimators (Saltelli et al. 2010; Jansen 1999), with V the population variance
of the pooled [f(A), f(B)] and mu its mean:

    S1_i = mean((f(B) - mu) * (f(AB_i) - f(A))) / V
    ST_i = mean((f(A) - f(AB_i))**2) / (2 V)

Confidence intervals: paired-row percentile bootstrap (the same row indices are
drawn for A, B and every AB_i, and mu and V are recomputed per resample).
Nothing is clipped to [0, 1]: small negative values are reported as estimated.
Aggregate interaction share = 1 - sum(S1)  (sum(ST - S1) double-counts).

Two interchangeable back-ends (project.json: sobol.estimator):
  "builtin" - the estimator above, percentile bootstrap intervals (default)
  "salib"   - SALib.sample.sobol + SALib.analyze.sobol (same Saltelli/Jansen estimators,
              SALib's own design layout; intervals = estimate +/- SALib's bootstrap half-width)
run_gsa.py computes the final surrogate indices with the configured back-end and
cross-checks them with the other one.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import qmc

from .distributions import Input, from_unit


def design(inputs: list[Input], n_base: int, seed) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (A, B, stacked) where stacked = [A; B; AB_1; ...; AB_d]."""
    d = len(inputs)
    U = qmc.Sobol(d=2 * d, scramble=True, seed=seed).random(n_base)
    A = from_unit(U[:, :d], inputs)
    B = from_unit(U[:, d:], inputs)
    blocks = [A, B]
    for i in range(d):
        ABi = A.copy()
        ABi[:, i] = B[:, i]
        blocks.append(ABi)
    return A, B, np.vstack(blocks)


def split(f: np.ndarray, n_base: int, d: int):
    f = np.asarray(f, dtype=float).reshape(d + 2, n_base)
    return f[0], f[1], f[2:]


def estimate(fA, fB, fAB):
    pooled = np.concatenate([fA, fB])
    mu, V = pooled.mean(), pooled.var()
    if not np.isfinite(V) or V <= 0:
        raise ValueError("output variance is zero or non-finite; Sobol indices are undefined")
    s1 = np.mean((fB - mu) * (fAB - fA), axis=1) / V
    st = 0.5 * np.mean((fA - fAB) ** 2, axis=1) / V
    return s1, st


def analyze(f, n_base: int, syms: list[str], bootstrap: int = 200, confidence: float = 0.95, seed=0) -> dict:
    d = len(syms)
    fA, fB, fAB = split(f, n_base, d)
    s1, st = estimate(fA, fB, fAB)
    rows = [{"sym": s, "s1": float(a), "st": float(b)} for s, a, b in zip(syms, s1, st)]
    share = {"estimate": float(1.0 - s1.sum()),
             "definition": "1 - sum(S1)"}
    if bootstrap and bootstrap > 0:
        rng = np.random.default_rng(seed)
        bs1 = np.empty((bootstrap, d))
        bst = np.empty((bootstrap, d))
        for b in range(bootstrap):
            idx = rng.integers(0, n_base, n_base)
            bs1[b], bst[b] = estimate(fA[idx], fB[idx], fAB[:, idx])
        a = (1.0 - confidence) / 2.0
        q = [a, 1.0 - a]
        s1q = np.quantile(bs1, q, axis=0)
        stq = np.quantile(bst, q, axis=0)
        for j, r in enumerate(rows):
            r.update(s1lo=float(s1q[0, j]), s1hi=float(s1q[1, j]), stlo=float(stq[0, j]), sthi=float(stq[1, j]))
        shq = np.quantile(1.0 - bs1.sum(axis=1), q)
        share.update(lo=float(shq[0]), hi=float(shq[1]),
                     definition=f"1 - sum(S1), paired-row percentile bootstrap {confidence:.0%} interval")
    return {"rows": rows, "interaction_share": share, "base_samples": n_base,
            "evaluations": n_base * (d + 2), "bootstrap_resamples": int(bootstrap or 0),
            "confidence_level": confidence}


ESTIMATORS = ("builtin", "salib")


def run(func, inputs: list[Input], n_base: int, seed, bootstrap: int = 200, confidence: float = 0.95,
        estimator: str = "builtin") -> dict:
    """Sobol analysis of a vectorised function func(X) -> y."""
    if estimator == "salib":
        return run_salib(func, inputs, n_base, seed, bootstrap, confidence)
    if estimator != "builtin":
        raise ValueError(f"sobol.estimator must be one of {ESTIMATORS}")
    _, _, X = design(inputs, n_base, seed)
    f = np.asarray(func(X), dtype=float).ravel()
    if f.shape[0] != X.shape[0] or not np.all(np.isfinite(f)):
        raise ValueError("model returned wrong shape or non-finite values")
    out = analyze(f, n_base, [i.sym for i in inputs], bootstrap, confidence, seed=[int(seed), 7])
    out["estimator"] = "builtin"
    return out


def run_salib(func, inputs: list[Input], n_base: int, seed, bootstrap: int = 200, confidence: float = 0.95) -> dict:
    """Same analysis through SALib. Sampling is done in the unit hypercube by SALib and
    mapped through each input's inverse CDF, so any supported distribution works."""
    from SALib.analyze import sobol as salib_analyze
    from SALib.sample import sobol as salib_sample

    d = len(inputs)
    problem = {"num_vars": d, "names": [i.sym for i in inputs], "bounds": [[0.0, 1.0]] * d}
    U = salib_sample.sample(problem, n_base, calc_second_order=False, scramble=True, seed=int(seed))
    X = from_unit(U, inputs)
    f = np.asarray(func(X), dtype=float).ravel()
    if f.shape[0] != X.shape[0] or not np.all(np.isfinite(f)):
        raise ValueError("model returned wrong shape or non-finite values")
    if f.var() <= 0:
        raise ValueError("output variance is zero or non-finite; Sobol indices are undefined")
    si = salib_analyze.analyze(problem, f, calc_second_order=False, num_resamples=max(int(bootstrap), 1),
                               conf_level=confidence, seed=int(seed))
    rows = []
    for j, inp in enumerate(inputs):
        s1, st, c1, ct = (float(si[k][j]) for k in ("S1", "ST", "S1_conf", "ST_conf"))
        rows.append({"sym": inp.sym, "s1": s1, "st": st, "s1lo": s1 - c1, "s1hi": s1 + c1, "stlo": st - ct, "sthi": st + ct})
    return {"rows": rows, "estimator": "salib",
            "interaction_share": {"estimate": float(1.0 - si["S1"].sum()),
                                  "definition": "1 - sum(S1) (SALib back-end: no interval)"},
            "base_samples": n_base, "evaluations": int(X.shape[0]), "bootstrap_resamples": int(bootstrap),
            "confidence_level": confidence}
