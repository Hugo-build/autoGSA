"""Surrogate for the absolute fore-aft RAFT mean ± 3σ envelope."""

import numpy as np
from scipy.interpolate import PchipInterpolator, RBFInterpolator


class BendingComponents:
    """Interpolate the mean by wind speed and log standard deviation in 3D."""

    def __init__(self, lower, upper):
        self.lower = np.asarray(lower)
        self.span = np.asarray(upper) - self.lower

    def fit(self, X, mean, std):
        if not np.all(np.isfinite(std) & (std > 0)):
            raise ValueError("Moment standard deviation must be finite and positive")
        winds, groups = np.unique(X[:, 0], return_inverse=True)
        means = np.bincount(groups, weights=mean) / np.bincount(groups)
        self.mean = PchipInterpolator(winds, means)
        self.log_std = RBFInterpolator(
            (X - self.lower) / self.span, np.log(std),
            kernel="thin_plate_spline", smoothing=0.003,
        )
        return self

    def predict_components(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != len(self.lower) or not np.all(np.isfinite(X)):
            raise ValueError("Expected a finite array with one column per RAFT input")
        wind = np.clip(X[:, 0], self.mean.x[0], self.mean.x[-1])
        return self.mean(wind), np.exp(self.log_std((X - self.lower) / self.span))

    def predict(self, X):
        mean, std = self.predict_components(X)
        return np.abs(mean) + 3 * std
