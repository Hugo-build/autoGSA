"""<Project> — simulator wrapper.

Contract: evaluate(X) takes an (n, d) float array whose columns follow the input order in
project.json (physical units) and returns an (n,) float array of the quantity of interest.
Raise on failure; never return NaN silently. Vectorise when the simulator allows; otherwise
loop and call the external tool / API per row.
"""
import numpy as np


def evaluate(X):
    X = np.atleast_2d(np.asarray(X, dtype=float))
    x1, x2, x3 = X.T
    return x1 + x2 * x3  # replace with the simulator call and post-processing


def model_checks():
    """Optional known-value checks of the model (not the surrogate). Return a list of
    {"name": str, "passed": bool, "detail": str}."""
    y = float(evaluate([[1.0, 2.0, 3.0]])[0])
    return [{"name": "known value y(1,2,3) = 7", "passed": abs(y - 7.0) < 1e-12, "detail": f"{y}"}]
