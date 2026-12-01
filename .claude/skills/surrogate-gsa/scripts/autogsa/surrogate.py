"""Gaussian-process (Kriging) surrogate with pool-based active learning.

Kernel (Eq. 31):  k = sigma_f^2 * Matern52_ARD(l_1..l_d) + sigma_n^2 * delta  (fixed nugget)
Inputs are min-max scaled to the unit hypercube (Eq. 30); responses are
standardised (normalize_y). With output_transform = "log" the GP is trained on
log(y) and predictions are recovered as exp(mu_log).

Acquisition functions (Eq. 32-35), chosen per project in project.json:

  max_variance       alpha = sigma(x)
  variance_distance  alpha = [sigma^2 + 2 |mu - mean_P(mu)| sigma] * d(x, X_train)
  log_amplitude      alpha = sigma_log * (1 + beta * max(0, (mu_log - mean_P) / std_P))

The next sample is the arg-max over a discrete candidate pool drawn from the
input distribution; chosen candidates are removed from the pool. A held-out
test set (excluded from the budget) is evaluated with the true model to track
R^2, MAE and RMSE after every new sample. Sobol indices of the surrogate are
recomputed every `sobol_checkpoint_every` samples.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from . import sobol
from .distributions import ConfigError, Input, sample, to_scaled

ACQUISITIONS = ("max_variance", "variance_distance", "log_amplitude")


class GPSurrogate:
    def __init__(self, inputs: list[Input], cfg: dict, seed: int):
        self.inputs = inputs
        self.cfg = cfg
        self.seed = seed
        self.log = cfg.get("output_transform", "none") == "log"
        self.warnings = 0
        self.gp = None

    def _kernel(self):
        d = len(self.inputs)
        ls_bounds = tuple(self.cfg.get("length_scale_bounds", [1e-2, 1e2]))
        return (ConstantKernel(1.0, (1e-3, 1e3))
                * Matern(length_scale=np.ones(d), length_scale_bounds=ls_bounds, nu=2.5)
                + WhiteKernel(self.cfg.get("nugget", 1e-6), noise_level_bounds="fixed"))

    def fit(self, X: np.ndarray, y: np.ndarray):
        t = np.log(y) if self.log else y
        kernel = self._kernel() if self.gp is None else self.gp.kernel_  # warm start from last optimum
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                      n_restarts_optimizer=int(self.cfg.get("n_restarts", 3)),
                                      random_state=self.seed)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            gp.fit(to_scaled(X, self.inputs), t)
        self.warnings += sum(issubclass(x.category, ConvergenceWarning) for x in w)
        self.gp = gp
        return self

    def predict_latent(self, X: np.ndarray, return_std=True):
        """Mean/std on the training scale (log(y) when output_transform == 'log')."""
        return self.gp.predict(to_scaled(X, self.inputs), return_std=return_std)

    def predict(self, X: np.ndarray) -> np.ndarray:
        mu = self.gp.predict(to_scaled(X, self.inputs))
        return np.exp(mu) if self.log else mu

    def hyperparameters(self) -> dict:
        k = self.gp.kernel_
        prod, white = k.k1, k.k2
        return {"signal_variance_normalized": float(prod.k1.constant_value),
                "length_scales_scaled_units": {i.sym: float(l) for i, l in
                                               zip(self.inputs, np.atleast_1d(prod.k2.length_scale))},
                "nugget": float(white.noise_level),
                "log_marginal_likelihood": float(self.gp.log_marginal_likelihood_value_)}


def acquisition(name: str, sur: GPSurrogate, pool: np.ndarray, X_train: np.ndarray, params: dict) -> np.ndarray:
    mu, sd = sur.predict_latent(pool)
    if name == "max_variance":
        return sd
    if name == "variance_distance":
        P = to_scaled(pool, sur.inputs)
        T = to_scaled(X_train, sur.inputs)
        dist = np.min(np.linalg.norm(P[:, None, :] - T[None, :, :], axis=2), axis=1)
        return (sd ** 2 + 2.0 * np.abs(mu - mu.mean()) * sd) * dist
    if name == "log_amplitude":
        beta = float(params.get("beta", 0.75))
        s = mu.std()
        z = np.maximum(0.0, (mu - mu.mean()) / s) if s > 0 else np.zeros_like(mu)
        return sd * (1.0 + beta * z)
    raise ConfigError(f"unknown acquisition {name}")


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {"r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2)))}


def validate_settings(al: dict, sur_cfg: dict):
    for key in ("n_init", "budget", "pool_size", "test_size", "sobol_checkpoint_every"):
        v = al.get(key)
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ConfigError(f"active_learning.{key} must be a positive integer")
    if al["n_init"] < 2:
        raise ConfigError("active_learning.n_init must be at least 2")
    if al["budget"] < al["n_init"]:
        raise ConfigError("active_learning.budget must be >= n_init")
    if al["pool_size"] < al["budget"] - al["n_init"]:
        raise ConfigError("active_learning.pool_size must exceed the number of acquisitions")
    if al.get("acquisition") not in ACQUISITIONS:
        raise ConfigError(f"active_learning.acquisition must be one of {ACQUISITIONS}")
    if sur_cfg.get("output_transform", "none") not in ("none", "log"):
        raise ConfigError("surrogate.output_transform must be 'none' or 'log'")


def _eval(model, X):
    y = np.asarray(model(X), dtype=float).ravel()
    if y.shape[0] != X.shape[0] or not np.all(np.isfinite(y)):
        raise ValueError("model returned wrong shape or non-finite values")
    return y


def run_active_learning(model, inputs: list[Input], al: dict, sur_cfg: dict, sobol_cfg: dict,
                        seed: int, progress=print) -> dict:
    validate_settings(al, sur_cfg)
    syms = [i.sym for i in inputs]
    ss = np.random.SeedSequence(seed)
    s_init, s_pool, s_test, s_sobol = (int(s.generate_state(1)[0]) for s in ss.spawn(4))

    X = sample(inputs, al["n_init"], s_init, "lhs")
    y = _eval(model, X)
    pool = sample(inputs, al["pool_size"], s_pool, "random")
    X_test = sample(inputs, al["test_size"], s_test, "random")
    y_test = _eval(model, X_test)
    if sur_cfg.get("output_transform") == "log" and (np.any(y <= 0) or np.any(y_test <= 0)):
        raise ValueError("output_transform 'log' requires strictly positive responses")

    cp_base = int(sobol_cfg.get("checkpoint_base_samples", 2048))
    _, _, X_cp = sobol.design(inputs, cp_base, s_sobol)
    sur = GPSurrogate(inputs, sur_cfg, seed)
    history, checkpoints, picks = [], [], []
    prev = None
    t0 = time.time()
    while True:
        sur.fit(X, y)
        n = len(y)
        m = metrics(y_test, sur.predict(X_test))
        history.append({"n_train": n, **m})
        if (n - al["n_init"]) % al["sobol_checkpoint_every"] == 0 or n == al["budget"]:
            res = sobol.analyze(sur.predict(X_cp), cp_base, syms, bootstrap=0)
            s1 = np.array([r["s1"] for r in res["rows"]])
            st = np.array([r["st"] for r in res["rows"]])
            change = None if prev is None else float(np.max(np.abs(np.concatenate([s1, st]) - prev)))
            prev = np.concatenate([s1, st])
            checkpoints.append({"n_train": n, "r2": m["r2"], "s1": s1.tolist(), "st": st.tolist(),
                                "max_index_change": change})
            progress(f"  n={n:4d}  R2={m['r2']:.4f}  RMSE={m['rmse']:.4g}  "
                     f"max dS={'—' if change is None else f'{change:.4f}'}")
        if n >= al["budget"]:
            break
        score = acquisition(al["acquisition"], sur, pool, X, al.get("acquisition_params", {}))
        k = int(np.argmax(score))
        x_new = pool[k:k + 1]
        pool = np.delete(pool, k, axis=0)
        y_new = _eval(model, x_new)
        if sur_cfg.get("output_transform") == "log" and y_new[0] <= 0:
            raise ValueError("non-positive response under log transform")
        picks.append({"n_train": n + 1, "score": float(score[k])})
        X = np.vstack([X, x_new])
        y = np.concatenate([y, y_new])

    return {"surrogate": sur, "X_train": X, "y_train": y, "history": history,
            "checkpoints": checkpoints, "acquisitions": picks,
            "model_evaluations": {"training": int(len(y)), "held_out_test": int(len(y_test))},
            "final_metrics": history[-1], "fit_warnings": sur.warnings,
            "seconds": time.time() - t0, "seeds": {"init": s_init, "pool": s_pool,
                                                  "test": s_test, "sobol_checkpoint": s_sobol}}
