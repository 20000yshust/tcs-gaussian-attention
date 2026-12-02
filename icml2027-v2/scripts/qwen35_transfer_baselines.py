"""Compute the four comparison forecasts using only the designated short calibration rows."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from finite_length import evaluate


CUTOFFS = dict(key_radius=7.5, query_radius=5.5)
COARSE = dict(step=.40, query_order=5, key_order=8, **CUTOFFS)
MEDIUM = dict(step=.37, query_order=7, key_order=12, query_panel_width=.5, **CUTOFFS)
FINE = dict(step=.31, query_order=9, key_order=16, query_panel_width=.5, **CUTOFFS)
REFINED = dict(step=.27, query_order=11, key_order=20, query_panel_width=.5, **CUTOFFS)


def short_grid(args):
    h, n = args
    return evaluate(h, [n], **COARSE)[0, 1]


def calibrated(args):
    target, h, dh_dr, lengths = args
    initial = evaluate(h, [lengths[0]], **MEDIUM)[0, 1]
    h += (target - initial) * dh_dr
    medium = evaluate(h, lengths, **MEDIUM)[:, 1]
    fine = evaluate(h, lengths, **FINE)[:, 1]
    residual = float(fine[0] - target)
    change = float(np.max(np.abs(fine - medium)))
    mesh = "fine"
    if abs(residual) > 3e-5 or change > 1e-4:
        h -= residual * dh_dr
        medium = evaluate(h, lengths, **FINE)[:, 1]
        fine = evaluate(h, lengths, **REFINED)[:, 1]
        residual = float(fine[0] - target)
        change = float(np.max(np.abs(fine - medium)))
        mesh = "refined"
    if abs(residual) > 3e-5 or change > 1e-4:
        raise ArithmeticError(f"Gaussian calibration needs refinement at H={h}: {residual=}, {change=}")
    return dict(target=float(target), strength=float(h), fitted=float(fine[0]), predicted=fine[1:].tolist(),
                mesh=mesh, refinement_change=change)


def run(args):
    protocol = json.loads((args.data / "qwen35-transfer-protocol.json").read_text())
    short, second = protocol["calibration_tokens"], protocol["power_law_second_length"]
    lengths = [short, *protocol["lengths"]]
    strengths = np.r_[np.arange(1., 6.01, .25), np.arange(6.5, 10., .5), np.arange(10., 17.)]
    targets, extra, labels = [], {}, []
    for tag in ("dense", "moe"):
        with np.load(args.data / f"qwen35-{tag}-panels.npz") as d:
            ids = np.flatnonzero(np.isin(d["context_ids"], protocol["reference_ids"]))
            cols = [int(np.flatnonzero((d["modes"] == "yarn") & (d["lengths"] == n)).item()) for n in (short, second)]
            if d["context_ids"][ids].tolist() != protocol["reference_ids"] or str(d["fields"][0]) != "gaussian_mark":
                raise ValueError("calibration IDs or fields differ from the protocol")
            marks = d["means"][..., 0]
            head_means = marks[ids][:, cols].mean(axis=(0, 2))
        r0, r1 = head_means.mean(axis=1)
        exponent = float(-np.log(r1 / r0) / np.log(second / short))
        extra[tag] = dict(mean_short=float(r0), mean_second=float(r1), power_exponent=exponent,
                          constant=[float(r0)] * (len(lengths) - 1),
                          power=(r0 * (np.asarray(lengths[1:]) / short) ** -exponent).tolist())
        for i, target in enumerate(np.r_[r0, head_means[0]]):
            labels.append((tag, i))
            targets.append(target)
    with ProcessPoolExecutor(args.workers) as pool:
        short_values = list(pool.map(short_grid, [(h, short) for h in strengths]))
        if min(targets) < min(short_values) or max(targets) > max(short_values):
            raise ArithmeticError("the Gaussian interpolation grid must bracket every head")
        inverse = PchipInterpolator(short_values, strengths, extrapolate=False)
        tasks = [(target, float(inverse(target)), float(inverse.derivative()(target)), lengths) for target in targets]
        fits = list(pool.map(calibrated, tasks))
    for tag, record in extra.items():
        selected = [fit for (name, _), fit in zip(labels, fits, strict=True) if name == tag]
        record.update(aggregate_fit=selected[0], head_fits=selected[1:], single_h=selected[0]["predicted"],
                      per_head=np.mean([h["predicted"] for h in selected[1:]], axis=0).tolist())
    # The response is in [0, sqrt(2/pi)]. Couple truncated non-self keys to the full law.
    truncation = math.sqrt(2 / math.pi) * (math.erfc(CUTOFFS["query_radius"] / math.sqrt(2))
                    + (max(lengths) - 1) * math.erfc(CUTOFFS["key_radius"] / math.sqrt(2)))
    report = dict(lengths=lengths[1:], strengths=strengths.tolist(), short_grid=short_values,
                  truncation_error_bound=truncation, meshes=[COARSE, MEDIUM, FINE, REFINED], models=extra)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("data/qwen35-transfer-baselines.json"))
    parser.add_argument("--workers", type=int, default=8)
    run(parser.parse_args())
