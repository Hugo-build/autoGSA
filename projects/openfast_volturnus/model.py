"""autoGSA adapter for the mcFAST IEA 15 MW / UMaineSemi deck."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MCFAST = Path(os.environ.get("MCFAST_ROOT", ROOT.parent / "mcFAST")).resolve()
TURBINE = "IEA-15-240-RWT"
SEMI = TURBINE + "-UMaineSemi"
WINDOW = (200, 800)
SMOKE_WINDOW = (0, 10)
TURBSIM = MCFAST / ".openfast/conda-4.2.1/bin/turbsim"
WIND_SEED = 101
GAMMA = 3.3
WIDTH, HEIGHT = 320, 296


def field(path, key, value=None):
    """Read or replace exactly one scalar in a pinned OpenFAST deck."""
    raw = path.read_bytes().decode("utf-8")
    pattern = re.compile(r'(?m)^([ \t]*)("[^"]+"|\S+)(?=[ \t]+' + re.escape(key) + r'\s)')
    matches = list(pattern.finditer(raw))
    if len(matches) != 1:
        raise ValueError(f"Expected one {key} in {path.name}")
    if value is not None:
        path.write_bytes(pattern.sub(lambda m: m[1] + str(value), raw).encode())
    return matches[0][2].strip('"')


def prepare_wind(inflow, wind, window, uv, env, resolution=None):
    """Use mcFAST's v4-compatible NTM generator in the staged deck."""
    if not os.access(TURBSIM, os.X_OK):
        raise FileNotFoundError(f"Missing TurbSim executable: {TURBSIM}")
    duration = window[1]
    folder = inflow.parent / "autoGSA_wind"
    script = MCFAST / "scripts/generate_turbsim_inputs.py"
    subprocess.run(uv + ["python", str(script), "--output-dir", str(folder),
                         "--wind-speeds", str(wind), "--seeds", str(WIND_SEED),
                         "--analysis-time", str(duration), "--wind-type", "NTM",
                         "--turbulence-category", "B"], check=True, env=env,
                   stdout=subprocess.DEVNULL)
    source, = folder.glob("*.in")
    deck = source.rename(folder / "wind.in")
    # mcFAST rounds URef to one decimal. Preserve continuous design coordinates.
    points, step = resolution or ((17 if window == SMOKE_WINDOW else 49), 0.05)
    for key, value in dict(URef=wind, PLExp=0.12, GridWidth=WIDTH, GridHeight=HEIGHT,
                           NumGrid_Y=points, NumGrid_Z=points, TimeStep=step, UsableTime=duration).items():
        field(deck, key, value)
    # The ETM template specifies GENERAL coherence even after selecting NTM.
    # Reset the coefficients too, so IECKAI uses its own IEC/identity defaults.
    if field(deck, "TurbModel") != "IECKAI":
        raise ValueError("Expected the IEC Kaimal turbulence model")
    for key in ("SCMod1", "SCMod2", "SCMod3", "InCDec1", "InCDec2", "InCDec3", "CohExp"):
        field(deck, key, '"default"')
    field(inflow, "WindType", 3)
    field(inflow, "FileName_BTS", '"autoGSA_wind/wind.bts"')
    print(f"TurbSim NTM B, URef={wind}, {points} x {points} over {WIDTH} x {HEIGHT} m, "
          f"dt={step} s, JONSWAP gamma={GAMMA}", flush=True)
    return deck


def stage(folder, sample, window, uv, env, resolution=None):
    wind, height, period = sample
    base = folder / "models" / TURBINE
    shutil.copytree(MCFAST / "models" / TURBINE, base)
    # Preserve the relative controller path configured by fetch_iea15mw.py.
    (folder / ".openfast").symlink_to(MCFAST / ".openfast", target_is_directory=True)
    fst = base / SEMI / f"{SEMI}.fst"
    inflow = fst.parent / field(fst, "InflowFile")
    sea = fst.parent / field(fst, "SeaStFile")
    servo = fst.parent / field(fst, "ServoFile")
    library = servo.parent / field(servo, "DLL_FileName")
    if not library.is_file():
        raise FileNotFoundError(f"Missing ROSCO controller: {library}")
    for path, settings in [
        (fst, dict(CompInflow=1, CompSeaSt=1, CompHydro=1, CompServo=1, OutFileFmt=2)),
        (inflow, dict(WindVxiList=0, WindVyiList=0, WindVziList=150)),
        (sea, {"WaveSeed(1)": -561580799}),
    ]:
        for key, expected in settings.items():
            if float(field(path, key)) != expected:
                raise ValueError(f"Expected {key}={expected} in {path.name}")
    if field(sea, "WaveSeed(2)") != "RANLUX":
        raise ValueError("Check the wave seed")
    if float(field(sea, "WaveTMax")) < window[1]:
        field(sea, "WaveTMax", window[1])
    deck = prepare_wind(inflow, wind, window, uv, env, resolution)
    configure_sea(sea, height, period)
    field(fst, "TStart", window[0])
    field(fst, "TMax", window[1])
    return fst, deck, sea, inflow


def configure_sea(sea, height, period):
    field(sea, "WaveMod", 2)
    field(sea, "WavePkShp", GAMMA)
    field(sea, "WaveHs", height)
    field(sea, "WaveTp", period)


def run_sample(sample, window=WINDOW, dry_run=False, case_dir=None, resolution=None):
    if not np.isfinite(sample).all() or np.any(np.asarray(sample) <= 0):
        raise ValueError("Expected finite positive U, Hs and Tp")
    run_id = uuid4().hex
    results = ROOT / "runs" / "openfast_samples"
    if case_dir is not None:
        case_dir.mkdir()
        results, run_id = case_dir, "openfast"
    uv = ["uv", "run", "--project", str(MCFAST), "--no-sync"]
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)  # mcFAST has its own uv environment.
    with TemporaryDirectory(dir=case_dir) as tmp:
        fst, deck, sea, inflow = stage(Path(tmp), sample, window, uv, env, resolution)
        cmd = uv + ["mcfast-run", str(fst), "--results-dir", str(results), "--run-id", run_id]
        if dry_run:
            subprocess.run(cmd + ["--dry-run"], check=True, env=env)
            return
        dest = results / run_id
        print(f"OpenFAST {sample} -> {dest.relative_to(ROOT)}", flush=True)
        wind_log = deck.with_suffix(".log")
        if case_dir is not None:
            for path in (deck, sea, inflow, fst):
                shutil.copy2(path, case_dir / path.name)
            wind_log = case_dir / "wind.log"
        with wind_log.open("w") as log:
            proc = subprocess.run([TURBSIM, deck.name], cwd=deck.parent, stdout=log,
                                  stderr=subprocess.STDOUT, env=env)
        if proc.returncode or not deck.with_suffix(".bts").is_file():
            raise RuntimeError("TurbSim failed: " + wind_log.read_text(errors="replace")[-1600:])
        if case_dir is not None:
            # Keep expensive fields for reprocessing without a second disk copy.
            os.link(deck.with_suffix(".bts"), case_dir / "wind.bts")
            shutil.copy2(deck.with_suffix(".sum"), case_dir / "wind.sum")
        try:
            subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL)
        finally:
            if case_dir is None and dest.is_dir():
                for path in (deck, wind_log, deck.with_suffix(".sum"), sea, inflow, fst):
                    if path.is_file():
                        shutil.copy2(path, dest / path.name)
        subprocess.run(uv + ["python", str(Path(__file__).with_name("read_peak.py")),
                             str(dest), fst.name, *map(str, sample), *map(str, window)], check=True, env=env)
        log = dest / "console.log"
        for line in log.read_text(errors="replace").splitlines():
            if "warning:" in line.lower() or "theory is invalid" in line.lower():
                print(line.strip(), flush=True)
        return json.loads((dest / "results.json").read_text())["peak_Nm"]


def evaluate(X):
    rows = np.atleast_2d(np.asarray(X, dtype=float))
    if rows.ndim != 2 or rows.shape[1] != 3:
        raise ValueError("Expected rows of U, Hs, Tp")
    return np.array([run_sample(row) for row in rows])


def model_checks():
    run_sample((10, 6, 12), dry_run=True)
    return [{"name": "TurbSim and JONSWAP preflight", "passed": True,
             "detail": "Checked deck and CLI paths. Each completed record requires varying hub wind."}]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=float, nargs=3, metavar=("U", "Hs", "Tp"), default=(10, 6, 12))
    parser.add_argument("--smoke", action="store_true", help="Run only the first 10 s, including startup")
    args = parser.parse_args()
    run_sample(args.sample, SMOKE_WINDOW if args.smoke else WINDOW, dry_run=not args.smoke)
