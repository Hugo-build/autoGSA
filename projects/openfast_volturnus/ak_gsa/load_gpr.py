"""Restore the OpenFAST AK predictor from a saved report without any solver calls."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

DEFAULT_REPORT = Path(__file__).resolve().parents[3] / "runs/openfast_volturnus_ak/latest/report.json"
COLUMNS = ["U", "Hs", "Tp"]


class PeakPredictor:
    """Predict peak absolute tower-base bending in N·m from physical inputs."""

    def __init__(self, result, config):
        self.run_id = result["run_id"]
        sur = result["surrogate"]
        inputs = config["inputs"]
        if (result["project"] != "openfast_volturnus_ak" or result["status"] != "completed"
                or [i["sym"] for i in inputs] != COLUMNS
                or config["surrogate"].get("input_transform") != {"U": "log"}
                or sur["output_transform"] != "log"
                or sur["kernel"] != "ConstantKernel * Matern(nu=2.5, ARD) + WhiteKernel(fixed)"):
            raise ValueError("Expected a completed log-wind OpenFAST AK checkpoint")
        self.low, self.high = [np.array([i["params"][k] for i in inputs], dtype=float)
                               for k in ("low", "high")]
        hp = sur["hyperparameters"]
        lengths = [hp["length_scales_scaled_units"][k] for k in COLUMNS]
        kernel = (ConstantKernel(hp["signal_variance_normalized"], "fixed")
                  * Matern(lengths, "fixed", nu=2.5) + WhiteKernel(hp["nugget"], "fixed"))
        data = sur["training_data"]
        # Rebuild the posterior factorization with the original sklearn normalization.
        self.gp = GaussianProcessRegressor(kernel=kernel, optimizer=None, normalize_y=True)
        self.gp.fit(self._scale(data["X"]), np.log(data["y"]))
        if not np.isclose(self.gp.log_marginal_likelihood_value_, hp["log_marginal_likelihood"],
                          atol=1e-7, rtol=1e-8):
            raise ValueError("Reconstructed likelihood differs from the saved checkpoint")

    def _scale(self, X):
        x = np.atleast_2d(np.asarray(X, dtype=float))
        if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
            raise ValueError("Expected finite rows of [U, Hs, Tp]")
        if np.any(x < self.low) or np.any(x > self.high):
            raise ValueError(f"Outside study bounds {self.low} to {self.high}")
        scaled = (x - self.low) / (self.high - self.low)
        scaled[:, 0] = np.log(x[:, 0]/self.low[0]) / np.log(self.high[0]/self.low[0])
        return scaled

    def predict(self, X):
        """Return one peak in N·m per [U (m/s), Hs (m), Tp (s)] row."""
        return np.exp(self.gp.predict(self._scale(X)))


def load_gpr(path=DEFAULT_REPORT):
    """Load report.json alone, or results.json with its matching sibling report."""
    path = Path(path)
    data = json.loads(path.read_text())
    if "surrogate" in data:
        report = json.loads(path.with_name("report.json").read_text())
        if data != report["results"]:
            raise ValueError("results.json and report.json do not match")
    else:
        report = data
    return PeakPredictor(report["results"], report["config"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs=3, type=float, help="U (m/s), Hs (m), Tp (s)")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    print(f"{load_gpr(args.report).predict(args.inputs)[0]:.8g} N·m")
