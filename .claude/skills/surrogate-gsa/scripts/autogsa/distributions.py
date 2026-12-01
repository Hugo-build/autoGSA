"""Input distributions, sampling and unit-hypercube scaling.

Every uncertain input is described in project.json as

    {"sym": "E", "name": "Young's modulus", "unit": "GPa",
     "distribution": "lognormal", "params": {"mean": 68.9, "cov": 0.05}}

Supported distributions
-----------------------
uniform    params: low, high
lognormal  params: mean, cov   (ARITHMETIC mean and coefficient of variation)
normal     params: mean, std

Inputs are assumed mutually independent. Samples are generated in the unit
hypercube (random, LHS or scrambled Sobol) and mapped through the inverse CDF.
For surrogate training, physical values are min-max scaled with the input's
scaling bounds (Eq. 30 of the paper): the uniform bounds, or the 0.1 / 99.9 %
quantiles for unbounded distributions. Scaling never clips values.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.stats import qmc

SUPPORTED = ("uniform", "lognormal", "normal")
_EPS = 1e-12
SCALING_QUANTILES = (0.001, 0.999)


class ConfigError(ValueError):
    """Raised for invalid project configuration."""


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigError(f"{label} must be a finite number, got {value!r}")
    return float(value)


@dataclass
class Input:
    sym: str
    name: str
    unit: str
    distribution: str
    params: dict

    def __post_init__(self):
        if not self.sym or not isinstance(self.sym, str):
            raise ConfigError("each input needs a non-empty 'sym'")
        if self.distribution not in SUPPORTED:
            raise ConfigError(f"input {self.sym}: distribution must be one of {SUPPORTED}")
        p = self.params
        if self.distribution == "uniform":
            lo, hi = _finite(p.get("low"), f"{self.sym}.low"), _finite(p.get("high"), f"{self.sym}.high")
            if not hi > lo:
                raise ConfigError(f"input {self.sym}: uniform needs high > low")
            self.frozen = stats.uniform(loc=lo, scale=hi - lo)
            self.bounds = (lo, hi)
        elif self.distribution == "lognormal":
            mean, cov = _finite(p.get("mean"), f"{self.sym}.mean"), _finite(p.get("cov"), f"{self.sym}.cov")
            if mean <= 0 or cov <= 0:
                raise ConfigError(f"input {self.sym}: lognormal needs mean > 0 and cov > 0")
            s = math.sqrt(math.log1p(cov * cov))
            self.frozen = stats.lognorm(s=s, scale=mean / math.sqrt(1.0 + cov * cov))
            self.bounds = tuple(float(v) for v in self.frozen.ppf(SCALING_QUANTILES))
        else:  # normal
            mean, std = _finite(p.get("mean"), f"{self.sym}.mean"), _finite(p.get("std"), f"{self.sym}.std")
            if std <= 0:
                raise ConfigError(f"input {self.sym}: normal needs std > 0")
            self.frozen = stats.norm(loc=mean, scale=std)
            self.bounds = tuple(float(v) for v in self.frozen.ppf(SCALING_QUANTILES))

    def ppf(self, u):
        return self.frozen.ppf(np.clip(u, _EPS, 1.0 - _EPS))

    def describe(self) -> str:
        p = self.params
        if self.distribution == "uniform":
            return f"Uniform [{p['low']:g}, {p['high']:g}] {self.unit}".strip()
        if self.distribution == "lognormal":
            return f"Lognormal, mean {p['mean']:g} {self.unit}, CoV {p['cov']:g}".replace("  ", " ")
        return f"Normal, mean {p['mean']:g} {self.unit}, std {p['std']:g}".replace("  ", " ")


def load_inputs(specs) -> list[Input]:
    if not isinstance(specs, list) or not specs:
        raise ConfigError("'inputs' must be a non-empty list")
    out, seen = [], set()
    for s in specs:
        if not isinstance(s, dict):
            raise ConfigError("each input must be an object")
        inp = Input(sym=s.get("sym"), name=s.get("name", s.get("sym")), unit=s.get("unit", ""),
                    distribution=s.get("distribution"), params=s.get("params", {}))
        if inp.sym in seen:
            raise ConfigError(f"duplicate input symbol {inp.sym}")
        seen.add(inp.sym)
        out.append(inp)
    return out


def from_unit(U: np.ndarray, inputs: list[Input]) -> np.ndarray:
    """Map unit-hypercube points to physical values through each inverse CDF."""
    return np.column_stack([inp.ppf(U[:, j]) for j, inp in enumerate(inputs)])


def sample(inputs: list[Input], n: int, seed, method: str = "random") -> np.ndarray:
    d = len(inputs)
    if method == "random":
        U = np.random.default_rng(seed).random((n, d))
    elif method == "lhs":
        U = qmc.LatinHypercube(d=d, seed=seed).random(n)
    elif method == "sobol":
        U = qmc.Sobol(d=d, scramble=True, seed=seed).random(n)
    else:
        raise ConfigError(f"unknown sampling method {method}")
    return from_unit(U, inputs)


def to_scaled(X: np.ndarray, inputs: list[Input]) -> np.ndarray:
    lo = np.array([i.bounds[0] for i in inputs])
    hi = np.array([i.bounds[1] for i in inputs])
    return (X - lo) / (hi - lo)
