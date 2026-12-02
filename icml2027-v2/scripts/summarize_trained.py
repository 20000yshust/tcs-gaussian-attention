"""Whole-stream paired estimates for finite-length attention measurements."""
import numpy as np


def combine(runs, manifest, archive, ids=None):
    rows, early_checks = [], []
    if ids is None:
        ids = [r["id"] for r in manifest["contexts"]]
    for i in ids:
        record = manifest["contexts"][i]
        with np.load(runs / f"context-{record['id']:03}.npz") as z:
            if int(z["context"]) != record["id"] or str(z["model_revision"]) != manifest["model_revision"]:
                raise ValueError("context/checkpoint identity mismatch")
            keys = {k: z[k] for k in ("strata", "fields", "lengths", "modes", "model_revision")}
            if "block_size" in z:
                keys["block_size"] = z["block_size"]
            if rows and any(not np.array_equal(keys[k], metadata[k]) for k in keys):
                raise ValueError("incompatible stream outputs")
            metadata = keys
            rows.append(z["means"])
            if "early_check" in z:
                early_checks.append(z["early_check"])
    if early_checks:
        metadata["early_checks"] = np.stack(early_checks)
    np.savez_compressed(archive, means=np.stack(rows), context_ids=ids, **metadata)


def interval(sample):
    return [float(x) for x in np.percentile(sample, [2.5, 97.5], axis=0)]


def summarize(panels, manifest, gaussian, reps, *, expected_heads=24, max_keys_per_row=2051):
    with np.load(panels) as d:
        means = d["means"]
        modes = d["modes"].tolist()
        lengths = d["lengths"].tolist()
        fields = d["fields"].tolist()
        strata = int(d["strata"])
    streams, columns, draws, heads, metrics = means.shape
    assert (columns, draws, heads, metrics) == (len(lengths), 2, expected_heads, 2) and np.isfinite(means).all()
    assert streams == len(manifest["contexts"])
    refs = np.array([r["split"] == "reference" for r in manifest["contexts"]])
    gauss = {n: v[1] for n, v in zip(gaussian["lengths"], gaussian["grids"][-1]["means"])}
    context_head = means.mean(axis=2)
    pooled = context_head.mean(axis=2)
    central = pooled.mean(axis=0)
    rng = np.random.default_rng(190731)
    paired = rng.integers(streams, size=(reps, streams))
    boot = pooled[paired].mean(axis=1)
    records, windows, overlaps = [], {}, {}
    for j, (mode, n) in enumerate(zip(modes, lengths)):
        row = {"mode": mode, "tokens": n, "dense_gaussian_H2_causal": gauss[n]}
        for m, name in enumerate(fields):
            row[name] = {"mean": float(central[j, m]), "se_stream": float(pooled[:, j, m].std(ddof=1) / np.sqrt(streams)),
                         "interval": interval(boot[:, j, m])}
        records.append(row)

    for mode in dict.fromkeys(modes):
        idx = [j for j, x in enumerate(modes) if x == mode]
        l, r = idx[0], idx[-1]
        span = np.log(lengths[r] / lengths[l])
        windows[mode] = {}
        for m, name in enumerate(fields):
            ratio = central[r, m] / central[l, m]
            ratios = boot[:, r, m] / boot[:, l, m]
            panel = means[..., m][:, [l, r]].mean(axis=(0, 3))
            panel_ratios = panel[1] / panel[0]
            if not panel_ratios.min() - 1e-12 <= ratio <= panel_ratios.max() + 1e-12:
                raise ArithmeticError("pooled ratio inconsistent with its two row panels")
            per_head = context_head.mean(0)[r, :, m] / context_head.mean(0)[l, :, m]
            windows[mode][name] = {
                "ratio": float(ratio), "paired_interval": interval(ratios),
                "effective_exponent": float(-np.log(ratio) / span),
                "exponent_interval": interval(-np.log(ratios) / span),
                "replicate_panel_ratios": panel_ratios.tolist(),
                "per_head_endpoint_ratios": per_head.tolist(),
            }
        windows[mode]["dense_gaussian_ratio"] = gauss[lengths[r]] / gauss[lengths[l]]
    for n in sorted(set(lengths[j] for j in range(columns) if modes[j] == "native")):
        a, b = [j for j in range(columns) if lengths[j] == n]
        overlaps[str(n)] = {name: {"yarn_over_native": float(central[b, m] / central[a, m]),
                                   "paired_interval": interval(boot[:, b, m] / boot[:, a, m])}
                             for m, name in enumerate(fields)}

    # Auxiliary absolute deviation from an independent, finite, same-mode reference.
    # Resample both disjoint splits and recompute the per-head reference for each replicate.
    ref_indices, eval_indices = np.flatnonzero(refs), np.flatnonzero(~refs)
    ref_draws = rng.choice(ref_indices, (reps, len(ref_indices)))
    eval_draws = rng.choice(eval_indices, (reps, len(eval_indices)))
    centered = []
    for j, (mode, n) in enumerate(zip(modes, lengths)):
        anchor = max(i for i, m in enumerate(modes) if m == mode)
        def deviation(data):
            mu = data[ref_indices, anchor].mean(0)
            return float(np.abs(data[eval_indices, j] - mu).mean())
        native = context_head[..., 1]
        center = deviation(native)
        bs = []
        for start in range(0, reps, 256):
            mu = native[ref_draws[start:start + 256], anchor].mean(1)
            evaluation = native[eval_draws[start:start + 256], j]
            bs.extend(np.abs(evaluation - mu[:, None]).mean(axis=(1, 2)))
        centered.append({"mode": mode, "tokens": n, "reference_tokens": lengths[anchor], "mean_abs_deviation": center,
                         "interval": interval(bs), "single_panel_deviations": [deviation(means[:, :, i, :, 1]) for i in range(2)]})
    return {"model": manifest["model"], "revision": manifest["model_revision"], "streams": streams, "heads": heads,
            "panels": draws, "strata_per_panel": strata, "reference_streams": int(refs.sum()),
            "bootstrap_replicates": reps, "bootstrap_seed": 190731,
            **({"max_keys_per_row": max_keys_per_row, "gaussian_mark_floor": float(np.sqrt(2 / (np.pi * max_keys_per_row)))}
               if max_keys_per_row is not None else {}),
            "rows": records, "windows": windows, "matched_position_settings": overlaps,
            "native_readout_reference_deviation": centered}


def block_sensitivity(primary, alternate):
    with np.load(primary) as base, np.load(alternate) as alt:
        subset = alt["context_ids"]
        assert np.array_equal(base["lengths"], alt["lengths"]) and np.array_equal(base["modes"], alt["modes"])
        if "block_size" in base:
            assert int(base["block_size"]) == 8192 and int(alt["block_size"]) == 4096
        x = base["means"][subset].mean(axis=(0, 2, 3))
        y = alt["means"].mean(axis=(0, 2, 3))
        ratio_differences = {}
        for mode in dict.fromkeys(base["modes"].tolist()):
            rows = np.flatnonzero(base["modes"] == mode)
            r = y[rows[-1]] / y[rows[0]] - x[rows[-1]] / x[rows[0]]
            ratio_differences[mode] = dict(zip(base["fields"].tolist(), r.tolist()))
        return {"stream_ids": subset.tolist(), "primary_block": 8192, "alternate_block": 4096,
                "max_relative_shift_of_means": dict(zip(base["fields"].tolist(), np.abs(y / x - 1).max(axis=0).tolist())),
                "endpoint_ratio_change": ratio_differences}
