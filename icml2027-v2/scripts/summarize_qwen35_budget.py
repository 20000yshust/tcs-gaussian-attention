"""Reconstruct the fresh corpus, lock the budgeted forecasts, or score the two experiments."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


STEM = "qwen35-budget-"
TAGS = ("dense", "moe")
METHODS = ("constant", "power", "cached", "cap65", "cap262", "full")


def path(data, name):
    return data / (STEM + name)


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def write(f, obj):
    f.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def verify_texts(data, p, manifest):
    old = [json.loads((data / name).read_text()) for name in p["exclusions"]]
    used = {a for m in old for row in m["contexts"] for a in row["article_ids"]}
    rows = manifest["contexts"]
    fresh = [a for row in rows for a in row["article_ids"]]
    if (any(m["dataset_revision"] != manifest["dataset_revision"] for m in old) or manifest["seed"] != p["fresh_seed"]
            or len(set(fresh)) != len(fresh) or used.intersection(fresh) or len({r["token_sha256"] for r in rows}) != len(rows)
            or [r["id"] for r in rows] != list(range(p["fresh_streams"])) or any(r["split"] != "evaluation" for r in rows)):
        raise ValueError("the new streams must use previously unseen articles and the designated evaluation split")
    return len(fresh)


def corpus(args, p):
    from trained_corpus import build, MODEL_35_DENSE
    prior, extra = [json.loads((args.data / s).read_text()) for s in p["exclusions"]]
    prior["contexts"] += extra["contexts"]
    with TemporaryDirectory() as tmp:
        excluded = Path(tmp) / "exclusions.json"
        write(excluded, prior)
        build(args.model, args.wiki, args.contexts, p["fresh_streams"], p["fresh_seed"], MODEL_35_DENSE,
              p["endpoint"], excluded)
    dest = args.contexts / "manifest.json"
    m = json.loads(dest.read_text())
    for row in m["contexts"]:
        row["split"] = "evaluation"
    verify_texts(args.data, p, m)
    dest.write_text(json.dumps(m, separators=(",", ":")) + "\n")


def stack(args, p, tag, stage, ids, frozen="", *, runs=None, tile=8192):
    original = args.data / f"qwen35-{tag}-contexts.json"
    revision = json.loads(original.read_text())["model_revision"]
    corpus_hash = digest(path(args.data, "contexts.json") if stage in ("observe", "downstream", "probes") else original)
    proto = digest(path(args.data, "protocol.json"))
    raw = {}
    meta = {"id", "revision", "frozen_sha256", "protocol_sha256", "corpus_sha256", "token_sha256", "tile"}
    fresh = json.loads(path(args.data, "contexts.json").read_text())["contexts"]
    directory = args.runs if runs is None else runs
    for i in ids:
        with np.load(directory / f"{stage}-{tag}-{i:03}.npz") as z:
            if int(z["id"]) != i or str(z["revision"]) != revision or str(z["frozen_sha256"]) != frozen:
                raise ValueError(f"incorrect checkpoint, forecast or ID for {stage} {tag} {i}")
            if stage in ("downstream", "probes"):
                if str(z["token_sha256"]) != fresh[i]["token_sha256"]:
                    raise ValueError("incorrect downstream text")
                # The original 8192-token runs used the script default before 'tile' was recorded.
                if stage == "downstream" and int(z.get("tile", 8192)) != tile:
                    raise ValueError(f"incorrect decoder tile for {tag} stream {i}")
            elif str(z["protocol_sha256"]) != proto or str(z["corpus_sha256"]) != corpus_hash:
                raise ValueError("incorrect protocol or source corpus")
            for k in sorted(set(z.files) - meta):
                value = z[k]
                if not np.isfinite(value).all():
                    raise ValueError("nonfinite measurement")
                raw.setdefault(k, []).append(value)
    return {f"{tag}_{k}": np.stack(v) for k, v in raw.items()}


def pack(args, p, stage, frozen=""):
    if stage == "forecast":
        stages = [("calibrate", p["reference_ids"]), ("forecast", range(p["draws"]))]
        name = "draws.npz"
    elif stage == "observe":
        stages, name = [(stage, range(p["fresh_streams"]))], "panels.npz"
    else:
        stages, name = [(stage, p["downstream"]["stream_ids"])], "downstream.npz"
    dest = path(args.data, name)
    if args.runs:
        combined = {}
        for op, ids in stages:
            for tag in TAGS:
                combined.update(stack(args, p, tag, op, ids, frozen))
        np.savez_compressed(dest, **combined, protocol_sha256=digest(path(args.data, "protocol.json")), frozen_sha256=frozen)
    with np.load(dest) as z:
        if str(z["protocol_sha256"]) != digest(path(args.data, "protocol.json")) or str(z["frozen_sha256"]) != frozen:
            raise ValueError("archive provenance mismatch")
    return dest


def predictions(z, p, tag):
    n, l, lo, hi = p["endpoint"], p["reference_tokens"], p["secondary_cap"], p["primary_cap"]
    short, second = (z[f"{tag}_n_{i}"].mean(axis=(0, 1)) for i in (l, p["short_power_second_length"]))
    beta = np.log(second / short) / np.log(p["short_power_second_length"] / l)
    output = dict(constant=short, power=short * (n / l) ** beta)
    draws = {k: z[f"{tag}_cap_{cap}_{field}"].mean(axis=1)
             for k, cap, field in [("cached", hi, "base"), ("cap65", lo, "prediction"),
                                   ("cap262", hi, "prediction"), ("full", n, "prediction")]}
    for cap, name in [(lo, "cap65"), (hi, "cap262")]:
        frac = cap / n
        expected = (z[f"{tag}_cap_{cap}_base"] + frac * z[f"{tag}_cap_{cap}_prefix_diff"]
                    + (1-frac) * z[f"{tag}_cap_{cap}_tail_diff"])
        np.testing.assert_allclose(expected.mean(axis=1), draws[name], rtol=1e-13)
    output.update({k: v.mean(axis=0) for k, v in draws.items()})
    return output, draws


def lock(args, p):
    fresh = path(args.data, "contexts.json")
    verify_texts(args.data, p, json.loads(fresh.read_text()))
    store = pack(args, p, "forecast")
    forecasts, checks = {}, {}
    with np.load(store) as z:
        for tag in TAGS:
            values, _ = predictions(z, p, tag)
            forecasts[tag] = {k: v.tolist() for k, v in values.items()}
            checks[tag] = {}
            with np.load(args.data / f"qwen35-{tag}-panels.npz") as old:
                for n in [p["reference_tokens"], p["short_power_second_length"]]:
                    c = np.flatnonzero((old["modes"] == "yarn") & (old["lengths"] == n)).item()
                    expected = old["means"][p["reference_ids"], c].mean(axis=2)
                    actual = z[f"{tag}_n_{n}"][..., :2]
                    checks[tag][str(n)] = np.max(np.abs(actual/expected-1), axis=(0,1)).tolist()
                    np.testing.assert_allclose(actual, expected, rtol=.003, atol=2e-7)
    write(path(args.data, "forecasts.json"), dict(protocol_sha256=digest(path(args.data,"protocol.json")),
          fresh_manifest_sha256=digest(fresh), draws_sha256=digest(store), metrics=p["metrics"], forecasts=forecasts,
          short_replay_max_relative_difference=checks))


def interval(a):
    return np.percentile(a, [2.5, 97.5], axis=0).T.tolist()


def verify_lock(data):
    locked = path(data, "forecasts.json")
    f = json.loads(locked.read_text())
    for field, item in [("protocol_sha256","protocol.json"), ("fresh_manifest_sha256","contexts.json"), ("draws_sha256","draws.npz")]:
        if digest(path(data, item)) != f[field]:
            raise ValueError("locked input changed")
    return f, digest(locked)


def score(args, p):
    f, hashed = verify_lock(args.data)
    obs_file = pack(args, p, "observe", hashed)
    rng = np.random.default_rng(p["bootstrap_seed"])
    ntext, ndraw, reps = p["fresh_streams"], p["draws"], p["bootstrap_replicates"]
    ix, iy = rng.integers(ntext, size=(reps,ntext)), rng.integers(ndraw, size=(reps,ndraw))
    n, lo, hi = p["endpoint"], p["secondary_cap"], p["primary_cap"]
    report, table = {}, []
    with np.load(path(args.data,"draws.npz")) as z, np.load(obs_file) as ob:
        for tag in TAGS:
            truth_rows = ob[f"{tag}_n_{n}"].mean(axis=1)
            truth, truth_bs = truth_rows.mean(axis=0), truth_rows[ix].mean(axis=1)
            pred, draws = predictions(z, p, tag)
            full_bs = draws["full"][iy].mean(axis=1)
            methods = {}
            for key in METHODS:
                np.testing.assert_array_equal(pred[key], f["forecasts"][tag][key])
                sim = draws[key][iy].mean(axis=1) if key in draws else pred[key]
                delta = (pred[key]-pred["full"])
                losses = np.abs(sim[..., None, :] - truth_rows[ix]).mean(axis=1)
                full_loss = np.abs(full_bs[:, None, :] - truth_rows[ix]).mean(axis=1)
                methods[key] = dict(prediction=pred[key].tolist(), relative_error=(pred[key]/truth-1).tolist(),
                    relative_error_95=interval(sim/truth_bs-1), difference_from_full=delta.tolist(),
                    difference_from_full_95=interval(sim-full_bs), stream_mae=np.abs(pred[key]-truth_rows).mean(0).tolist(),
                    mae_minus_full_95=interval(losses-full_loss))
            bank = z[f"{tag}_bank_seconds"].mean()
            times = {str(cap):float(z[f"{tag}_cap_{cap}_seconds"].mean() + (bank / ndraw if cap<n else 0.)) for cap in [lo,hi,n]}
            times["one_time_bank"] = float(bank)
            report[tag] = dict(observed=truth.tolist(),observed_95=interval(truth_bs),methods=methods,mean_seconds_per_draw=times)
            for col, label in enumerate([r"$R_Z$",r"$A_V$",r"$A_O$"]):
                row = [("27B" if tag=="dense" else "122B-A10B") if col==0 else "", label, f"{truth[col]:.5f}"]
                row += [f"{100*methods[k]['relative_error'][col]:+.2f}" for k in METHODS]
                table.append(" & ".join(row) + r" \\")
    write(path(args.data,"results.json"),dict(frozen_sha256=hashed,metrics=p["metrics"],methods=list(METHODS),models=report))
    (args.tables/"qwen35-budget.tex").write_text("\n".join(table)+"\n")


def downstream_resamples(p):
    n = len(p["downstream"]["stream_ids"])
    rng = np.random.default_rng(p["bootstrap_seed"] + 1)
    return rng.integers(n, size=(p["bootstrap_replicates"], n))


def suffix_means(scores, design):
    expected = (len(design["stream_ids"]), design["targets_per_stream"], len(design["branches"]), 3)
    if scores.shape != expected or not np.isfinite(scores).all() or np.any(scores[:, :, 0, 1:] != 0):
        raise ValueError("incorrect suffix scores or unmodified control")
    return scores.mean(axis=1, dtype=np.float64)


def downstream(args, p):
    _, hashed = verify_lock(args.data)
    raw = pack(args, p, "downstream", hashed)
    if args.runs:
        checks = {tag: json.loads((args.runs/f"downstream-check-{tag}.json").read_text()) for tag in TAGS}
        for tag, row in checks.items():
            old = json.loads((args.data / f"qwen35-{tag}-contexts.json").read_text())
            if (row["revision"] != old["model_revision"] or row["projected_update_max_rel"] > .002
                    or max(row["attention_relative_l2_vs_dense_fp32"].values()) > .007):
                raise ValueError("upstream reference checks do not match the endpoint implementation")
        write(path(args.data, "checks.json"), checks)
    n = len(p["downstream"]["stream_ids"])
    idx = downstream_resamples(p)
    output, table = {}, []
    with np.load(raw) as z:
        for tag in TAGS:
            b = suffix_means(z[f"{tag}_scores"], p["downstream"])
            probes = z[f"{tag}_old_mass"]
            clean = z[f"{tag}_duplicate_clean"]
            if (probes.shape != (n, p["downstream"]["mass_probes"]) or not np.all((probes >= 0) & (probes <= 1))
                    or clean.shape != (n, p["downstream"]["targets_per_stream"], 3) or not np.isfinite(clean).all()):
                raise ValueError("incorrect distant-mass probes or duplicate full branch")
            mass = probes.mean(axis=1, dtype=np.float64)
            result = dict(nll_full=float(b[:,0,0].mean()), old_mass=float(mass.mean()),old_mass_95=interval(mass[idx].mean(1)))
            duplicate = clean.mean(axis=1, dtype=np.float64)
            duplicate_delta = duplicate - b[:, 0]
            result["duplicate_clean"] = dict(mean_nll_delta=float(duplicate_delta[:, 0].mean()),
                max_abs_stream_nll_delta=float(np.abs(duplicate_delta[:, 0]).max()),
                kl=float(duplicate[:,1].mean()), disagreement=float(duplicate[:,2].mean()),
                intervals=interval(duplicate_delta[idx].mean(1)), per_stream=duplicate_delta.tolist())
            for j, key in enumerate(["recent","zero"],1):
                values = np.stack([b[:,j,0]-b[:,0,0],b[:,j,1],b[:,j,2]],axis=1)
                mean = values.mean(0)
                ci = interval(values[idx].mean(1))
                versus_repeat = values - duplicate_delta
                result[key] = dict(nll=float(b[:,j,0].mean()), metrics=["delta_nll","kl","top1_disagreement"],
                                   means=mean.tolist(), intervals=ci, per_stream=values.tolist(),
                                   minus_duplicate_means=versus_repeat.mean(0).tolist(),
                                   minus_duplicate_intervals=interval(versus_repeat[idx].mean(1)))
                row = [("27B" if tag=="dense" else "122B-A10B") if j==1 else "",
                       "Recent 32K" if j==1 else "Zero update", f"{b[:,j,0].mean():.4f}",
                       f"{mean[0]:+.4f}",f"$[{ci[0][0]:+.4f},{ci[0][1]:+.4f}]$",f"{mean[1]:.4f}",f"{100*mean[2]:.2f}"]
                table.append(" & ".join(row)+r" \\")
            output[tag] = result
    write(path(args.data,"downstream.json"),dict(frozen_sha256=hashed, raw_sha256=digest(raw), streams=n,
          stream_ids=p["downstream"]["stream_ids"], targets=p["downstream"]["targets_per_stream"], models=output))
    (args.tables/"qwen35-downstream.tex").write_text("\n".join(table)+"\n")


def diagnostics(args, p):
    _, frozen = verify_lock(args.data)
    primary = path(args.data, "downstream.npz")
    design = p["downstream"]
    ids = design["stream_ids"]
    idx = downstream_resamples(p)
    store = path(args.data, "diagnostics.npz")
    protocol = digest(path(args.data, "protocol.json"))
    if args.runs:
        values = {}
        for tag in TAGS:
            values.update(stack(args, p, tag, "probes", ids, frozen))
            values.update(stack(args, p, tag, "downstream", ids, frozen, runs=args.runs/"tile-4096", tile=4096))
        np.savez_compressed(store, **values, protocol_sha256=protocol, frozen_sha256=frozen,
                            stream_ids=ids, primary_tile=8192, alternate_tile=4096)

    models = {}
    with np.load(primary) as main, np.load(store) as extra:
        if (any(str(z["protocol_sha256"]) != protocol or str(z["frozen_sha256"]) != frozen for z in (main, extra))
                or not np.array_equal(extra["stream_ids"], ids)
                or int(extra["primary_tile"]) != 8192 or int(extra["alternate_tile"]) != 4096):
            raise ValueError("incorrect diagnostic archive or stream order")
        for tag in TAGS:
            rows = extra[f"{tag}_rows"]
            if (rows.shape != (len(ids), design["mass_probes"], 4) or not np.isfinite(rows).all()
                    or (rows < 0).any() or (rows[:, :, 0] > 1).any() or (rows[:, :, 1] == 0).any()):
                raise ValueError("invalid distant-mass or update measurements")
            # The final three columns are mean squares over projected hidden coordinates.
            streams = rows.mean(axis=1, dtype=np.float64)
            means = streams.mean(axis=0)
            boot = streams[idx].mean(axis=1)
            mass_difference = rows[:, :, 0].astype(np.float64) - main[f"{tag}_old_mass"]
            probes = dict(distant_mass=float(means[0]),
                          max_abs_mass_difference_vs_decoder=float(np.abs(mass_difference).max()),
                          rms_full=float(np.sqrt(means[1])), rms_recent=float(np.sqrt(means[2])),
                          rms_change=float(np.sqrt(means[3])), relative_rms_change=float(np.sqrt(means[3]/means[1])),
                          relative_rms_change_95=interval(np.sqrt(boot[:, 3]/boot[:, 1])))

            original = suffix_means(main[f"{tag}_scores"], design)
            alternate = suffix_means(extra[f"{tag}_scores"], design)
            repeats = extra[f"{tag}_duplicate_clean"].mean(axis=1, dtype=np.float64) - alternate[:, 0]
            tiling = dict(identical_token_scores=bool(np.array_equal(main[f"{tag}_scores"], extra[f"{tag}_scores"])),
                          full_nll=float(alternate[:, 0, 0].mean()),
                          repeat_full_delta_nll=float(repeats[:, 0].mean()), repeat_full_kl=float(repeats[:, 1].mean()),
                          repeat_full_top1_disagreement=float(repeats[:, 2].mean()))
            for j, branch in enumerate(design["branches"][1:], 1):
                old = original[:, j, 0] - original[:, 0, 0]
                new = alternate[:, j, 0] - alternate[:, 0, 0]
                shift = new - old
                tiling[branch] = dict(delta_nll=float(new.mean()), delta_nll_95=interval(new[idx].mean(axis=1)),
                                      per_stream_delta_nll=new.tolist(), shift_from_primary=float(shift.mean()),
                                      shift_95=interval(shift[idx].mean(axis=1)),
                                      max_abs_stream_shift=float(np.abs(shift).max()))
            models[tag] = dict(probes=probes, alternate_tiling=tiling)
    write(path(args.data, "diagnostics.json"),
          dict(frozen_sha256=frozen, primary_sha256=digest(primary), diagnostics_sha256=digest(store),
               stream_ids=ids, primary_tile=8192, alternate_tile=4096, models=models))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["corpus","lock","score","downstream","diagnostics"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--tables", type=Path, default=Path("tables"))
    parser.add_argument("--runs", type=Path, help="repack raw GPU measurements when present")
    parser.add_argument("--wiki", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--contexts", type=Path)
    args=parser.parse_args()
    {"corpus":corpus,"lock":lock,"score":score,"downstream":downstream,"diagnostics":diagnostics}[args.stage](
        args, json.loads(path(args.data,"protocol.json").read_text()))
