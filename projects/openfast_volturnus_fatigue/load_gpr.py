"""Fit or reload the short-term fatigue predictor in physical units."""
import json
from pathlib import Path

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

LATEST = Path(__file__).resolve().parents[2]/"runs/openfast_volturnus_fatigue/latest/report.json"


class FatigueGP:
    def __init__(self, cfg, X, y, hp=None):
        settings = cfg["surrogate"]
        self.low, self.high = [np.array([s["params"][k] for s in cfg["inputs"]], float)
                               for k in ("low", "high")]
        self.log_wind = bool(settings["input_transform"])
        self.log_del = settings["output_transform"] == "log"
        if hp is None:
            kernel = ConstantKernel(1.0, (1e-3,1e3)) * Matern(
                np.ones(3), tuple(settings["length_scale_bounds"]), nu=2.5)
        else:
            ls = [hp["length_scales_scaled_units"][s["sym"]] for s in cfg["inputs"]]
            kernel = ConstantKernel(hp["signal_variance_normalized"], "fixed") * Matern(ls,"fixed",nu=2.5)
        self.gp = GaussianProcessRegressor(
            kernel=kernel + WhiteKernel(settings["nugget"], "fixed"), normalize_y=True,
            optimizer=None if hp else "fmin_l_bfgs_b", random_state=cfg["seed"],
            n_restarts_optimizer=0 if hp else settings["n_restarts"])
        self.gp.fit(self.scale(X), np.log(y) if self.log_del else y)

    def scale(self, X):
        x = np.atleast_2d(np.asarray(X, float))
        if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
            raise ValueError("Expected finite [U, Hs, Tp] rows")
        if np.any(x < self.low) or np.any(x > self.high):
            raise ValueError("Outside study bounds")
        z = (x-self.low)/(self.high-self.low)
        if self.log_wind:
            z[:,0] = np.log(x[:,0]/self.low[0])/np.log(self.high[0]/self.low[0])
        return z

    def predict(self, X):
        """Return damage-equivalent moment ranges in N·m."""
        y = self.gp.predict(self.scale(X))
        return np.exp(y) if self.log_del else y


def load_gpr(path=LATEST):
    report = json.loads(Path(path).read_text())
    if report["project"] != "openfast_volturnus_fatigue":
        raise ValueError("Expected a fatigue report")
    sur = report["results"]["surrogate"]
    return FatigueGP(report["config"], **sur["training_data"], hp=sur["hyperparameters"])
