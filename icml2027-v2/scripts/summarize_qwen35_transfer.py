"""Freeze short-text predictions, then score them on the new article-disjoint streams."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


TAGS = ("dense", "moe")
COMPARATORS = ("single_h", "per_head", "constant", "power")
EXPANDED = ("expanded_replace", "expanded_distinct")
METHODS = (*COMPARATORS, "block", "sensitivity", *EXPANDED, "continuous")
STEM = "qwen35-transfer-"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def draw_keys(p):
    return dict(block=p["primary_block_size"], sensitivity=p["sensitivity_block_size"],
                **{k: k for k in (*EXPANDED, "continuous")})


def collect(runs, protocol, path, protocol_hash, forecast_hash, data):
    forecast = not forecast_hash
    stage = "forecast" if forecast else "observe"
    ids = list(range(protocol["synthetic_streams_per_block_size"])) if forecast else protocol["evaluation_ids"]
    sizes = list(draw_keys(protocol).values()) if forecast else [0]
    combined = dict(ids=ids, lengths=protocol["lengths"], protocol_sha256=protocol_hash, forecast_sha256=forecast_hash)
    for tag, heads in zip(TAGS, (24, 32), strict=True):
        revision = json.loads((data / f"qwen35-{tag}-contexts.json").read_text())["model_revision"]
        for size in sizes:
            rows = []
            for i in ids:
                with np.load(runs / f"{tag}-{stage}-{size}-{i:03}.npz") as d:
                    actual_size = protocol["primary_block_size"] if isinstance(size, str) else size
                    if (int(d["id"]) != i or int(d["size"]) != actual_size or d["lengths"].tolist() != protocol["lengths"]
                            or str(d["revision"]) != revision or str(d["protocol_sha256"]) != protocol_hash
                            or str(d["forecast_sha256"]) != forecast_hash):
                        raise ValueError(f"mismatched metadata on {tag}, {size}, {i}")
                    if size in EXPANDED and (str(d["library_protocol_sha256"]) != digest(data / (STEM + "library-protocol.json"))
                            or str(d["extra_manifest_sha256"]) != digest(data / (STEM + "library-contexts.json"))):
                        raise ValueError("expanded-library source differs from the frozen design")
                    if size == "continuous" and str(d["state_protocol_sha256"]) != digest(data / (STEM + "state-protocol.json")):
                        raise ValueError("state comparison refers to a different protocol")
                    row = d["marks"]
                    if (row.shape != (len(protocol["lengths"]), protocol["panels"], heads)
                            or not np.all((row > 0) & (row <= np.sqrt(2 / np.pi) + 1e-6))):
                        raise ValueError("invalid panel means")
                    rows.append(row)
            combined[f"{tag}_{size}" if forecast else tag] = np.stack(rows)
    np.savez_compressed(path, **combined)


def lock(args, p, protocol_hash):
    data = args.data
    draws = data / (STEM + "draws.npz")
    base = data / (STEM + "baselines.json")
    library_protocol = data / (STEM + "library-protocol.json")
    state_protocol = data / (STEM + "state-protocol.json")
    amended = json.loads(library_protocol.read_text())
    if amended["original_protocol_sha256"] != protocol_hash or json.loads(state_protocol.read_text())["original_protocol_sha256"] != protocol_hash:
        raise ValueError("library protocol was specified for another original protocol")
    if args.runs:
        collect(args.runs, p, draws, protocol_hash, "", data)
    baselines = json.loads(base.read_text())
    if baselines["lengths"] != p["lengths"]:
        raise ValueError("comparison lengths changed")
    forecasts = {}
    with np.load(draws) as d:
        if str(d["protocol_sha256"]) != protocol_hash or str(d["forecast_sha256"]) != "":
            raise ValueError("draws must come from the short-prefix forecasting stage")
        for tag in TAGS:
            methods = {key: baselines["models"][tag][key] for key in COMPARATORS}
            for key, size in draw_keys(p).items():
                methods[key] = d[f"{tag}_{size}"].mean(axis=(0, 2, 3)).tolist()
            forecasts[tag] = methods
    result = dict(protocol_sha256=protocol_hash, library_protocol_sha256=digest(library_protocol),
                  state_protocol_sha256=digest(state_protocol),
                  library_manifest_sha256=digest(data / (STEM + "library-contexts.json")),
                  baselines_sha256=digest(base), draws_sha256=digest(draws),
                  lengths=p["lengths"], forecasts=forecasts)
    write_json(data / (STEM + "forecasts.json"), result)


def check_corpus(manifest, data, evaluation_ids):
    records = manifest["contexts"]
    for tag in TAGS:
        old = json.loads((data / f"qwen35-{tag}-contexts.json").read_text())
        if old["contexts"] != records[:24] or old["dataset_revision"] != manifest["dataset_revision"]:
            raise ValueError("corpus continuation mismatch")
    articles = [a for r in records for a in r["article_ids"]]
    if ([r["id"] for r in records] != list(range(24)) + evaluation_ids or len(articles) != len(set(articles))
            or len({r["token_sha256"] for r in records}) != len(records)):
        raise ValueError("duplicate articles, stream hashes or IDs")
    short = json.loads((data / (STEM + "library-contexts.json")).read_text())
    extra_articles = [a for r in short["contexts"] for a in r["article_ids"]]
    if (len(extra_articles) != len(set(extra_articles)) or set(extra_articles).intersection(articles)
            or short["dataset_revision"] != manifest["dataset_revision"]):
        raise ValueError("expanded reference library must be article-disjoint from every million-token stream")
    return sum(len(records[i]["article_ids"]) for i in evaluation_ids)


def interval(samples):
    return np.percentile(samples, [2.5, 97.5], axis=0).T.tolist()


def score_model(tag, protocol, locked, draws, observed, eval_ix, draw_ix, fits):
    obs = observed[tag].mean(axis=(2, 3))
    truth = obs.mean(axis=0)
    boot_obs = obs[eval_ix]
    boot_mean = boot_obs.mean(axis=1)
    forecasts = locked["forecasts"][tag]
    result = dict(observed=truth.tolist(), observed_95=interval(boot_mean), methods={})
    losses = {}
    sizes = draw_keys(protocol)
    for key in METHODS:
        pred = np.array(forecasts[key])
        if key in sizes:
            sampled = draws[f"{tag}_{sizes[key]}"].mean(axis=(2, 3))
            boot_pred = sampled[draw_ix].mean(axis=1)
            mc_se = sampled.std(axis=0, ddof=1) / np.sqrt(len(sampled))
        else:
            boot_pred = np.broadcast_to(pred, boot_mean.shape)
            mc_se = np.zeros_like(pred)
        abs_errors = np.abs(pred - obs).mean(axis=0)
        losses[key] = np.abs(boot_pred[:, None, :] - boot_obs).mean(axis=1)
        result["methods"][key] = dict(predicted=pred.tolist(), mc_se=mc_se.tolist(), relative_error=(pred / truth - 1).tolist(),
                                      relative_error_95=interval(boot_pred / boot_mean - 1), stream_mae=abs_errors.tolist())
    primary = result["methods"]["block"]
    for key, method in result["methods"].items():
        method["mae_minus_primary"] = (np.array(method["stream_mae"]) - primary["stream_mae"]).tolist()
        method["mae_minus_primary_95"] = interval(losses[key] - losses["block"])
        expanded = result["methods"]["expanded_distinct"]
        method["mae_minus_distinct"] = (np.array(method["stream_mae"]) - expanded["stream_mae"]).tolist()
        method["mae_minus_distinct_95"] = interval(losses[key] - losses["expanded_distinct"])
        method["mae_minus_continuous"] = (np.array(method["stream_mae"]) - result["methods"]["continuous"]["stream_mae"]).tolist()
        method["mae_minus_continuous_95"] = interval(losses[key] - losses["continuous"])
    endpoint = protocol["lengths"].index(protocol["primary_endpoint"])
    head_truth = observed[tag][:, endpoint].mean(axis=(0, 1))
    gaussian_heads = np.array([fit["predicted"][endpoint] for fit in fits])
    result["endpoint_heads"] = dict(observed=head_truth.tolist(), per_head=gaussian_heads.tolist())
    for key, size in sizes.items():
        result["endpoint_heads"][key] = draws[f"{tag}_{size}"][:, endpoint].mean(axis=(0, 1)).tolist()
    return result


def score(args, p, protocol_hash):
    data = args.data
    draw_path, obs_path = (data / (STEM + x) for x in ("draws.npz", "panels.npz"))
    frozen = data / (STEM + "forecasts.json")
    forecast_hash, locked = digest(frozen), json.loads(frozen.read_text())
    baseline_path = data / (STEM + "baselines.json")
    if (locked["protocol_sha256"] != protocol_hash or digest(draw_path) != locked["draws_sha256"]
            or digest(data / (STEM + "library-protocol.json")) != locked["library_protocol_sha256"]
            or digest(data / (STEM + "state-protocol.json")) != locked["state_protocol_sha256"]
            or digest(data / (STEM + "library-contexts.json")) != locked["library_manifest_sha256"]
            or digest(baseline_path) != locked["baselines_sha256"]):
        raise ValueError("frozen forecast inputs differ")
    manifest_path = data / (STEM + "contexts.json")
    if args.runs:
        if not args.manifest:
            raise ValueError("repacking observations requires the 48-stream corpus manifest")
        corpus = json.loads(args.manifest.read_text())
        check_corpus(corpus, data, p["evaluation_ids"])
        manifest_path.write_bytes(args.manifest.read_bytes())
        collect(args.runs, p, obs_path, protocol_hash, forecast_hash, data)
    articles = check_corpus(json.loads(manifest_path.read_text()), data, p["evaluation_ids"])
    rng = np.random.default_rng(p["bootstrap_seed"])
    ne, ns = len(p["evaluation_ids"]), p["synthetic_streams_per_block_size"]
    eval_ix = rng.integers(ne, size=(p["bootstrap_replicates"], ne))
    draw_ix = rng.integers(ns, size=(p["bootstrap_replicates"], ns))
    baselines = json.loads(baseline_path.read_text())["models"]
    with np.load(draw_path) as draws, np.load(obs_path) as obs:
        if (str(obs["forecast_sha256"]) != forecast_hash or str(obs["protocol_sha256"]) != protocol_hash
                or obs["ids"].tolist() != p["evaluation_ids"] or obs["lengths"].tolist() != p["lengths"]):
            raise ValueError("archived observations do not match the locked forecasts or sampling protocol")
        results = {tag: score_model(tag, p, locked, draws, obs, eval_ix, draw_ix, baselines[tag]["head_fits"])
                   for tag in TAGS}
    write_json(data / (STEM + "results.json"), dict(forecasts_sha256=forecast_hash, new_articles=articles,
               new_streams=ne, lengths=p["lengths"], primary_endpoint=p["primary_endpoint"],
               interval_condition="fixed calibration library; whole independent evaluation texts and Monte Carlo draws",
               models=results))
    means = [f"{v:.5f}" for tag in TAGS for v in results[tag]["observed"]]
    rows = [" & ".join([r"Observed $R_Z$", *means]) + r" \\", r"\midrule"]
    labels = (r"One Gaussian $H$", r"Per-head Gaussian $H_h$", "32K constant", "32K/64K power law",
              "4K hidden blocks", "2K hidden blocks", "4K hidden, expanded library",
              "4K hidden, distinct sources", "4K tokens, continuous state")
    for k, label in zip(METHODS, labels, strict=True):
        errors = [f"{100 * v:+.1f}" for tag in TAGS for v in results[tag]["methods"][k]["relative_error"]]
        rows.append(" & ".join([label, *errors]) + r" \\")
    args.table.write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["lock", "score"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, help="repack per-stream GPU outputs before this stage")
    parser.add_argument("--manifest", type=Path, help="the original generator manifest for all 48 streams")
    parser.add_argument("--table", type=Path, default=Path("tables/qwen35-transfer.tex"))
    args = parser.parse_args()
    protocol = args.data / (STEM + "protocol.json")
    (lock if args.stage == "lock" else score)(args, json.loads(protocol.read_text()), digest(protocol))
