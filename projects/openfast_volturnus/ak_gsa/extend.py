"""Extend an archived AK design, refitting after each variance-reduction batch."""
from launch import HERE, ROOT, Project, sample, np, json, datetime, timezone, uuid4
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from autogsa.surrogate import GPSurrogate
from autogsa.distributions import to_scaled

PROJECT = Project(HERE)
BASE = ROOT / "runs" / PROJECT.name
SOURCE = BASE / "20261216T065227Z-a8c1c70f"
COUNT = 8


def read(path):
    return json.loads(path.read_text())


def training(parent=SOURCE):
    if read(SOURCE / "project.json") != PROJECT.config:
        raise ValueError("Study configuration changed")
    result = read(parent / "results.json")
    if (parent.parent != BASE or result["run_id"] != parent.name or
            result["project"] != PROJECT.name or result["status"] != "completed"):
        raise ValueError("Expected an immutable completed checkpoint")
    data = result["surrogate"]["training_data"]
    return np.array(data["X"]), np.array(data["y"])


class WindGP(GPSurrogate):
    def warp(self, X):
        x = np.array(X, dtype=float, copy=True)
        low, high = self.inputs[0].bounds
        x[:, 0] = low + (high-low)*np.log(x[:, 0]/low)/np.log(high/low)
        return x

    def fit(self, X, y):
        return super().fit(self.warp(X), y)

    def predict(self, X):
        return super().predict(self.warp(X))

    def predict_latent(self, X, return_std=True):
        return super().predict_latent(self.warp(X), return_std)


def fit(X, y):
    cfg = dict(PROJECT.config["surrogate"], nugget=0.03)
    return WindGP(PROJECT.inputs, cfg, PROJECT.seed).fit(X, y)


def design(parent=SOURCE, count=COUNT):
    X, y = training(parent)
    sur = fit(X, y)
    size = PROJECT.config["active_learning"]["pool_size"]
    seed = PROJECT.seed + 3 + len(y) - PROJECT.config["active_learning"]["budget"]
    pool = sample(PROJECT.inputs, size, seed, "random")
    mu, cov = sur.gp.predict(to_scaled(sur.warp(pool), PROJECT.inputs), return_cov=True)
    # First-order physical-scale variance reduction, integrated over the uniform pool.
    noise = sur.cfg["nugget"] * np.var(np.log(y))
    weights = np.exp(2*mu)
    picks, gains = [], []
    for _ in range(count):
        diag = cov.diagonal()
        score = (np.square(cov) @ weights - weights*noise*(2*diag-noise)) / (size*diag)
        score[picks] = -np.inf
        k = int(np.argmax(score))
        picks.append(k)
        gains.append(float(score[k]))
        c = cov[:, k].copy()
        c[k] -= noise
        cov -= np.outer(c, c)/diag[k]
    return pool[picks], gains, seed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--parent", default=read(BASE / "latest/results.json")["run_id"])
    parser.add_argument("--size", type=int, choices=range(1, 11), default=4)
    parser.add_argument("--batches", type=int, default=1)
    args = parser.parse_args()
    assert callable(PROJECT.model)
    PROJECT.module.model_checks()
    parent = BASE / args.parent
    for _ in range(args.batches):
        rows, gains, seed = design(parent, args.size)
        print(parent.name, rows, flush=True)
        if not args.run:
            break
        run = BASE / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
        folder = run / "cases" / "batch"
        folder.mkdir(parents=True)
        print(run.relative_to(ROOT), flush=True)
        (folder / "inputs.json").write_text(json.dumps(rows.tolist(), indent=2))
        plan = dict(parent=parent.name, gains=gains, pool_seed=seed, count=args.size)
        (run / "plan.json").write_text(json.dumps(plan, indent=2))
        with ThreadPoolExecutor(max_workers=args.size) as pool:
            list(pool.map(partial(PROJECT.module.solve, folder), enumerate(rows, 1)))
        from assess import assess
        assess(run)
        parent = run
