"""Run a fixed-sea-state sweep. Launch from the autoGSA repository root."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
import traceback
from uuid import uuid4

from model import GAMMA, ROOT, WIND_SEED, run_sample

SPEEDS = list(range(6, 25, 2))
HS, TP = 6, 12
WINDOW = (200, 4000)
RESOLUTION = (25, 0.05)


def simulate(root, speed):
    case = root / f"U{speed:02d}"
    try:
        run_sample((speed, HS, TP), window=WINDOW, case_dir=case, resolution=RESOLUTION)
        row = json.loads((case / "openfast/results.json").read_text())
        return dict(row, status="completed")
    except Exception as exc:
        (root / f"U{speed:02d}.error.log").write_text(traceback.format_exc())
        return {"U": speed, "status": "failed", "error": str(exc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=len(SPEEDS), help="Concurrent cases within CPU and RAM limits")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    workers = min(args.workers, max(1, int(cpus * 0.85)), len(SPEEDS))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    os.environ["GFORTRAN_UNBUFFERED_PRECONNECTED"] = "y"
    if args.dry_run:
        for speed in SPEEDS:
            run_sample((speed, HS, TP), window=WINDOW, dry_run=True, resolution=RESOLUTION)
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = ROOT / "runs/openfast_wind_sweep" / f"{stamp}-{uuid4().hex[:8]}"
    root.mkdir(parents=True)
    print(root.relative_to(ROOT), flush=True)
    settings = dict(speeds_mps=SPEEDS, Hs=HS, Tp=TP, gamma=GAMMA, wind_seed=WIND_SEED,
                    window_s=WINDOW, duration_s=WINDOW[1], workers=workers,
                    coherence="IECKAI defaults (IEC, NONE, NONE)", grid_points_yz=[RESOLUTION[0]] * 2, wind_time_step_s=RESOLUTION[1])
    (root / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(simulate, root, u) for u in SPEEDS]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(row, flush=True)
            if row["status"] == "failed" and not any(r["status"] == "completed" for r in rows):
                if len(rows) >= workers:
                    for pending in futures:
                        pending.cancel()
                    break
    for future in futures:
        if not future.cancelled() and future.result() not in rows:
            rows.append(future.result())
    completed = sum(r["status"] == "completed" for r in rows)
    result = dict(settings, completed=completed, cases=sorted(rows, key=lambda r: r["U"]))
    with (root / "results.json").open("x") as out:
        json.dump(result, out, indent=2)
    return int(completed != len(SPEEDS))


if __name__ == "__main__":
    raise SystemExit(main())
