"""Case I — Ishigami function (analytical pseudo limit-state function).

    y = sin(x1) + a sin^2(x2) + b x3^4 sin(x1),   x_i ~ U(-pi, pi),  a = 7, b = 0.1

Strongly nonlinear, with a pure x1-x3 interaction (x3 has S1 = 0 but ST > 0).
Closed-form Sobol indices are given in project.json (reference.type = analytical).
"""
import math

import numpy as np

A, B = 7.0, 0.1


def evaluate(X):
    """Vectorised model: X has columns [x1, x2, x3]; returns y with shape (n,)."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    x1, x2, x3 = X[:, 0], X[:, 1], X[:, 2]
    return np.sin(x1) + A * np.sin(x2) ** 2 + B * x3 ** 4 * np.sin(x1)


def analytical_indices(a=A, b=B):
    p = math.pi
    V = a * a / 8 + b * p ** 4 / 5 + b * b * p ** 8 / 18 + 0.5
    V1 = 0.5 * (1 + b * p ** 4 / 5) ** 2
    V2 = a * a / 8
    V13 = b * b * p ** 8 * (1 / 18 - 1 / 50)
    return {"x1": (V1 / V, (V1 + V13) / V), "x2": (V2 / V, V2 / V), "x3": (0.0, V13 / V)}


def model_checks():
    """Known-value checks of the model implementation (not of the surrogate)."""
    y0 = float(evaluate([[0.0, 0.0, 0.0]])[0])
    y1 = float(evaluate([[math.pi / 2, math.pi / 2, 1.0]])[0])
    return [
        {"name": "y(0,0,0) = 0", "passed": abs(y0) < 1e-12, "detail": f"{y0:.3e}"},
        {"name": "y(pi/2, pi/2, 1) = 1 + a + b", "passed": abs(y1 - (1 + A + B)) < 1e-12, "detail": f"{y1:.12f}"},
    ]
