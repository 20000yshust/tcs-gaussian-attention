"""Measure three fourth-layer observables and time capped and full upstream forecasts."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from qwen35_length import dense_rows, load_model, prepare
from qwen35_transfer import block_indices, reference_library
from trained_attention import encode, sample_rows
from trained_corpus import CHECKPOINTS, MODEL_35_DENSE, MODEL_35_MOE


MODELS = {"dense": MODEL_35_DENSE, "moe": MODEL_35_MOE}


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def readings(model, hidden, panels):
    """Return panel means for all strata and their upper half, using the actual output projection."""
    positions, inverse = np.unique(np.concatenate([v.ravel() for v in panels.values()]), return_inverse=True)
    q, k, v = prepare(model, hidden, positions, "yarn")
    selected = torch.as_tensor(positions, device=hidden.device)
    gate = model.attention.q_proj(hidden[selected]).view(len(q), q.shape[1], -1).chunk(2, dim=-1)[1].sigmoid()
    out = []
    for start in range(0, len(q), 32):
        end = min(start + 32, len(q))
        stop = min(len(hidden), 128 * ((int(positions[end - 1]) + 128) // 128))
        mark, values = dense_rows(q[start:end], k, v, selected[start:end], stop,
                                  model.attention.scaling, return_vectors=True)
        pre = values.float().norm(dim=-1).mean(dim=-1) / math.sqrt(values.shape[-1])
        projected = model.attention.o_proj((values * gate[start:end]).reshape(end - start, -1))
        post = projected.float().norm(dim=-1) / math.sqrt(projected.shape[-1])
        out.append(torch.stack([mark.mean(dim=-1), pre, post], dim=-1))
    vals = torch.cat(out).cpu().numpy()
    shape = next(iter(panels.values())).shape
    rows = vals[inverse].reshape(len(panels), *shape, 3)
    if not np.isfinite(rows).all() or (rows <= 0).any() or rows[..., 0].max() > math.sqrt(2 / math.pi) + 1e-6:
        raise ArithmeticError("invalid row observables")
    return {n: (group.mean(axis=1, dtype=np.float64), group[:, shape[1] // 2:].mean(axis=1, dtype=np.float64))
            for n, group in zip(panels, rows, strict=True)}


def synthetic(model, raw, bank, p, draw, cap):
    end, size = p["endpoint"], p["block_size"]
    blocks = block_indices(*raw.shape, size, end, draw, p["draw_seed"])
    panels = sample_rows([end] if cap == end else [end, cap], p["strata"], p["row_offset_draw"] + draw)
    token_blocks = raw.reshape(-1, size)[blocks[:math.ceil(cap / size)]]
    continuous = encode(model, token_blocks.ravel()[:cap], 8192, model.modeling)
    current, tail = readings(model, continuous, {cap: panels[cap]})[cap]
    if cap == end:
        return {"prediction": current}
    del continuous
    width = bank.shape[-1]
    idx = torch.as_tensor(blocks, device=bank.device)
    hidden = bank.view(-1, size, width).index_select(0, idx).view(-1, width)[:end]
    cached = readings(model, hidden, panels)
    base = cached[end][0]
    prefix_diff, tail_diff = current - cached[cap][0], tail - cached[cap][1]
    prediction = base + (cap / end) * prefix_diff + (1 - cap / end) * tail_diff
    return dict(prediction=prediction, base=base, prefix_diff=prefix_diff, tail_diff=tail_diff,
                continuous_prefix=current, cached_prefix=cached[cap][0])


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


def run(args):
    p = json.loads(args.protocol.read_text())
    manifest = json.loads((args.contexts / "manifest.json").read_text())
    checkpoint = MODELS[args.tag]
    revision, tokenizer = CHECKPOINTS[checkpoint]
    if (CHECKPOINTS[manifest["model"]][1] != tokenizer or checksum(args.model / "tokenizer.json") != tokenizer
            or manifest["model_revision"] != CHECKPOINTS[manifest["model"]][0]):
        raise ValueError("checkpoint or tokenizer mismatch")
    protocol_hash = checksum(args.protocol)
    frozen_hash = ""
    if args.stage == "observe":
        frozen = json.loads(args.locked.read_text())
        if (frozen["protocol_sha256"] != protocol_hash or manifest["seed"] != p["fresh_seed"]
                or frozen["fresh_manifest_sha256"] != checksum(args.contexts / "manifest.json")
                or len(manifest["contexts"]) != p["fresh_streams"]
                or any(row["split"] != "evaluation" for row in manifest["contexts"])):
            raise ValueError("locked forecast or fresh text mismatch")
        eligible = range(p["fresh_streams"])
        frozen_hash = checksum(args.locked)
    else:
        ref = json.loads(args.reference_manifest.read_text())
        if len(manifest["contexts"]) != 24 or manifest["contexts"] != ref["contexts"]:
            raise ValueError("expect the original calibration corpus")
        eligible = range(p["draws"]) if args.stage == "forecast" else p["reference_ids"]
    if not set(args.ids) <= set(eligible) or len(set(args.ids)) != len(args.ids):
        raise ValueError("unexpected IDs")
    model = load_model(args.model, checkpoint)
    bank = raw = None
    bank_seconds = 0.
    caps = [p["secondary_cap"], p["primary_cap"], p["endpoint"]]
    if args.stage == "forecast":
        n = p["reference_tokens"]
        raw = np.stack([np.load(args.contexts / f"context-{i:03}.npy", mmap_mode="r")[:n] for i in p["reference_ids"]])
        encode(model, raw[0], 8192, model.modeling)
        bank, bank_seconds = timed(lambda: reference_library(model, args.contexts, dict(reference_ids=p["reference_ids"],
                                                                                       calibration_tokens=n)))
        for cap in caps:
            synthetic(model, raw, bank, p, p["draws"] + 1, cap)
    args.out.mkdir(parents=True, exist_ok=True)
    for i in args.ids:
        record = {}
        if args.stage == "forecast":
            for cap in (caps if i % 2 == 0 else caps[::-1]):
                output, duration = timed(lambda: synthetic(model, raw, bank, p, i, cap))
                record.update({f"cap_{cap}_{k}": v for k, v in output.items()})
                record[f"cap_{cap}_seconds"] = duration
            record["bank_seconds"] = bank_seconds
        else:
            lengths = [p["endpoint"]] if args.stage == "observe" else [p["reference_tokens"], p["short_power_second_length"]]
            tokens = np.load(args.contexts / f"context-{i:03}.npy", mmap_mode="r")[:max(lengths)].copy()
            if args.stage == "observe" and hashlib.sha256(tokens.tobytes()).hexdigest() != manifest["contexts"][i]["token_sha256"]:
                raise ValueError("incorrect fresh tokens")
            row_id = p["row_offset_test"] + i if args.stage == "observe" else i
            hidden = encode(model, tokens, 8192, model.modeling)
            scores = readings(model, hidden, sample_rows(lengths, p["strata"], row_id))
            record.update({f"n_{n}": scores[n][0] for n in lengths})
        path = args.out / f"{args.stage}-{args.tag}-{i:03}.npz"
        with path.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f, **record, id=i, revision=revision, protocol_sha256=protocol_hash,
                                frozen_sha256=frozen_hash, corpus_sha256=checksum(args.contexts / "manifest.json"))
        path.with_suffix(".part").replace(path)
        print(path.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["calibrate", "forecast", "observe"])
    parser.add_argument("--tag", choices=MODELS, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--contexts", type=Path, required=True)
    parser.add_argument("--reference-manifest", type=Path)
    parser.add_argument("--protocol", type=Path, default=Path("data/qwen35-budget-protocol.json"))
    parser.add_argument("--locked", type=Path, default=Path("data/qwen35-budget-forecasts.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ids", type=int, nargs="+", required=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with torch.inference_mode():
        run(parser.parse_args())
