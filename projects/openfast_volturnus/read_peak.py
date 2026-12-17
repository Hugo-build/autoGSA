"""Read the binary history using mcFAST's own environment."""
import json
from pathlib import Path
import sys

import numpy as np


def peak(times, channels, start, end):
    moment = channels["TwrBsMyt"]
    speed = channels["Wind1VelX"]
    if moment["unit"] != "kN-m" or speed["unit"] != "m/s":
        raise ValueError("Unexpected moment or wind units")
    if (len(times) < 2 or not np.isfinite(times).all() or
            not np.allclose(times[[0, -1]], [start, end], atol=1e-5, rtol=0) or
            not np.allclose(np.diff(times), 0.025, atol=1e-6)):
        raise ValueError("Incomplete or unexpected output time grid")
    loads = moment["values"]
    speeds = speed["values"]
    if speeds.shape != times.shape or not np.isfinite(speeds).all() or np.ptp(speeds) == 0:
        raise ValueError("Expected finite, varying TurbSim wind at hub height")
    if loads.shape != times.shape or not np.isfinite(loads).all() or not loads.any():
        raise ValueError("Invalid tower-base history")
    return float(np.max(np.abs(loads))) * 1000


if __name__ == "__main__":
    from mcfast.results import read_results

    directory, model = sys.argv[1:3]
    wind, height, period, start, end = map(float, sys.argv[3:])
    source, times, channels = read_results(Path(directory), model)
    result = {"source": source, "U": wind, "Hs": height, "Tp": period,
              "wind_mean_mps": float(np.mean(channels["Wind1VelX"]["values"])),
              "wind_std_mps": float(np.std(channels["Wind1VelX"]["values"])),
              "window_s": [start, end], "peak_Nm": peak(times, channels, start, end)}
    with (Path(directory) / "results.json").open("x") as output:
        json.dump(result, output, indent=2)
