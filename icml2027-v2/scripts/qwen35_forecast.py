"""Fit a single rank-one Gaussian strength at 32K on 12 streams and predict held-out 1M response."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from finite_length import evaluate


LENGTHS = [32_768, 1_000_000]
COARSE = dict(step=.40, query_order=5, key_order=8)
MEDIUM = dict(step=.27, query_order=8, key_order=12)
FINE = dict(step=.19, query_order=10, key_order=16)


@lru_cache(maxsize=100)
def coarse_short(h):
    return evaluate(h, LENGTHS[:1], **COARSE)[0, 1]


def fit(target):
    h = brentq(lambda strength: coarse_short(strength) - target, 0., 8., xtol=1e-7)
    slope = (coarse_short(h + .005) - coarse_short(h - .005)) / .01
    # Correct the coarse root with the refined quadrature, then verify the actual short response.
    h += (target - evaluate(h, LENGTHS[:1], **MEDIUM)[0, 1]) / slope
    medium = evaluate(h, LENGTHS, **MEDIUM)[:, 1]
    fine = evaluate(h, LENGTHS, **FINE)[:, 1]
    err = float(np.abs(fine - medium).max())
    if abs(fine[0] - target) > 2e-5 or err > 2e-5:
        raise ArithmeticError("unresolved Gaussian quadrature or short-length calibration")
    return {"target": float(target), "effective_H": float(h), "fitted_32k": float(fine[0]),
            "predicted_1m": float(fine[1]), "max_last_grid_change": err}


def forecast(args):
    directory, tag = args
    prefix = f"qwen35-{tag}"
    manifest = json.loads((directory / f"{prefix}-contexts.json").read_text())
    with np.load(directory / f"{prefix}-panels.npz") as d:
        select = (d["modes"] == "yarn") & np.isin(d["lengths"], LENGTHS)
        z = d["means"][..., 0][:, select].mean(axis=(2, 3))
    reference = np.array([r["split"] == "reference" for r in manifest["contexts"]])
    calibration, held = z[reference, 0], z[~reference, 1]
    rng = np.random.default_rng(100703)
    cal_boot = rng.choice(calibration, (20_000, len(calibration))).mean(axis=1)
    held_boot = rng.choice(held, (20_000, len(held))).mean(axis=1)
    central = fit(calibration.mean())
    bounds = [fit(t) for t in np.percentile(cal_boot, [2.5, 97.5])]
    return tag, {"model": manifest["model"], "position_setting": "static_yarn_factor_4",
                 "calibration_length": LENGTHS[0], "evaluation_length": LENGTHS[1],
                 "calibration_streams": int(reference.sum()), "evaluation_streams": len(held),
                 "fit": central, "fits_at_calibration_bootstrap_limits": bounds,
                 "heldout_mean": float(held.mean()), "heldout_95_interval": np.percentile(held_boot, [2.5, 97.5]).tolist(),
                 "forecast_relative_error": float(central["predicted_1m"] / held.mean() - 1)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("data/qwen35-forecast.json"))
    args = parser.parse_args()
    with ProcessPoolExecutor(2) as pool:
        results = dict(pool.map(forecast, [(args.data, t) for t in ("dense", "moe")]))
    args.out.write_text(json.dumps({"reference_family": "causal rank-one Gaussian marked head",
                                   "meshes": [COARSE, MEDIUM, FINE], "bootstrap_seed": 100703,
                                   "bootstrap_replicates": 20_000, "models": results}, indent=2) + "\n")
