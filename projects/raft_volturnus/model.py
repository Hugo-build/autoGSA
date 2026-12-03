"""Single-turbine RAFT adapter for fore-aft tower-base loads."""

import argparse
from contextlib import redirect_stdout
from copy import deepcopy
import json
from math import pi
from pathlib import Path
import sys

from FLife import Dirlik, SpectralData
import numpy as np
import raft
import yaml


BASELINE = Path(__file__).with_name("baseline.yaml")
INPUTS = ("wind_speed", "wave_height", "wave_period")
DEMO_FATIGUE_EXPONENT = 4.0


def stage_design(baseline, sample):
    """Copy the aligned reference case and patch its environmental conditions."""
    values = np.asarray(sample, dtype=float)
    if values.shape != (3,) or not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("Provide positive finite wind speed, Hs and Tp in that order.")

    design = deepcopy(baseline)
    cases = design["cases"]
    keys = cases["keys"]
    row = cases["data"][0]
    if len(keys) != len(row) or len(set(keys)) != len(keys):
        raise ValueError("Invalid or ambiguous RAFT case columns.")
    row[keys.index("turbulence")] = "IIB_NTM"
    for key, value in zip(INPUTS, values):
        row[keys.index(key)] = float(value)
    cases["data"] = [row]
    return design


def tower_base_outputs(model, fatigue_exponent, case_index):
    """Extract the RAFT extrema and a Dirlik moment-range DEL at 1 Hz."""
    metrics = model.results["case_metrics"][case_index][0]
    peak = float(metrics["Mbase_max"][0])
    minimum = float(metrics["Mbase_min"][0])
    mean = float(metrics["Mbase_avg"][0])
    sigma = float(metrics["Mbase_std"][0])
    psd = metrics["Mbase_PSD"][:, 0]
    omega = model.w
    dw = float(omega[1] - omega[0])
    if not np.all(np.isfinite(psd)) or np.any(psd < 0):
        raise ValueError("Invalid RAFT tower-base moment spectrum.")

    m0 = float(np.sum(psd) * dw)
    if not np.allclose([peak, minimum], [mean + 3 * sigma, mean - 3 * sigma]):
        raise ValueError("RAFT tower-base extrema do not match mean plus/minus 3 sigma.")
    if not np.isclose(m0, sigma**2, rtol=1e-6, atol=0):
        raise ValueError("Tower-base PSD integral does not match RAFT variance.")

    del_nm = 0.0
    bandwidth_ratio = None
    if m0 > 0:
        # Convert density to per-Hz. Give the endpoints full bin weight in
        # FLife's trapezoidal integration to match RAFT's spectral moments.
        psd_hz = psd * (2 * pi)
        psd_hz[[0, -1]] *= 2
        spectral = SpectralData(input={"PSD": psd_hz, "f": omega / (2 * pi)})
        bandwidth_ratio = float(spectral.alpha2)
        # FLife integrates amplitudes. Convert to full ranges and use a
        # reference cycle rate of one cycle per second.
        life = Dirlik(spectral).get_life(C=1.0, k=fatigue_exponent)
        if not np.isfinite(life) or life <= 0:
            raise ValueError("Dirlik fatigue calculation did not return a positive finite result.")
        del_nm = float(2 * (1 / life) ** (1 / fatigue_exponent))
    return {
        "fore_aft_peak_absolute_3sigma_Nm": max(abs(peak), abs(minimum)),
        "fore_aft_DEL_dirlik_1Hz_Nm": del_nm,
        "fore_aft_max_signed_Nm": peak,
        "fore_aft_min_signed_Nm": minimum,
        "spectral_bandwidth_ratio": bandwidth_ratio,
    }


def evaluate_samples(samples, fatigue_exponent):
    """Return peak, fatigue and diagnostic results in input row order."""
    if not np.isfinite(fatigue_exponent) or fatigue_exponent <= 0:
        raise ValueError("The Wöhler exponent must be positive and finite.")
    with BASELINE.open() as file:
        baseline = yaml.safe_load(file)
    designs = [stage_design(baseline, sample) for sample in samples]
    if not designs:
        return []

    # RAFT processes all rows on the same structure and hydrodynamic setup.
    design = designs[0]
    design["cases"]["data"] = [item["cases"]["data"][0] for item in designs]
    model = raft.Model(design)
    model.analyzeCases(display=0)
    return [
        tower_base_outputs(model, fatigue_exponent, case_index)
        for case_index in range(len(designs))
    ]


def evaluate_peak(samples):
    """Scalar response for the exploratory autoGSA bending project."""
    return np.array([
        row["fore_aft_peak_absolute_3sigma_Nm"]
        for row in evaluate_samples(samples, DEMO_FATIGUE_EXPONENT)
    ])


def evaluate_fatigue(samples):
    """Scalar response for the exploratory autoGSA fatigue project."""
    return np.array([
        row["fore_aft_DEL_dirlik_1Hz_Nm"]
        for row in evaluate_samples(samples, DEMO_FATIGUE_EXPONENT)
    ])


def model_checks():
    """Check both response extractors on the same representative RAFT case."""
    sample = [10.0, 6.0, 12.0]
    row, = evaluate_samples([sample], DEMO_FATIGUE_EXPONENT)
    peak = row["fore_aft_peak_absolute_3sigma_Nm"]
    del_moment = row["fore_aft_DEL_dirlik_1Hz_Nm"]
    ratio = row["spectral_bandwidth_ratio"]
    return [
        {"name": "RAFT 3σ absolute bending envelope",
         "passed": bool(np.isfinite(peak) and peak > 0),
         "detail": "Extractor checks both signed extrema against mean ± 3σ before returning the absolute peak."},
        {"name": "Tower-base spectrum and Dirlik DEL",
         "passed": bool(np.isfinite(del_moment) and del_moment > 0 and 0 < ratio <= 1),
         "detail": "Extractor checks that integrated RAFT spectral variance matches the reported variance."},
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=float, nargs=3, action="append", required=True,
                        metavar=("WIND_MPS", "HS_M", "TP_S"))
    parser.add_argument("--fatigue-exponent", type=float, required=True)
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        results = evaluate_samples(args.sample, args.fatigue_exponent)
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
