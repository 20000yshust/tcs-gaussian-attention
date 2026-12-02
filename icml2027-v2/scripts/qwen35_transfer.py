"""Draw long attention forecasts from short reference prefixes or measure untouched text streams."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from qwen35_length import load_model, measure
from trained_attention import encode, sample_rows
from trained_corpus import CHECKPOINTS, MODEL_35_DENSE, MODEL_35_MOE


def reference_library(model, folder, protocol, extra=None):
    ids, n = protocol["reference_ids"], protocol["calibration_tokens"]
    sources = [(folder, i, None) for i in ids]
    if extra:
        for row in json.loads((extra / "manifest.json").read_text())["contexts"]:
            sources.append((extra, row["id"], row["token_sha256"]))
    bank = model.embed_tokens.weight.new_empty((len(sources), n, model.config.hidden_size))
    for slot, (directory, stream, checksum) in enumerate(sources):
        prefix = np.load(directory / f"context-{stream:03}.npy", mmap_mode="r")[:n].copy()
        if checksum and hashlib.sha256(prefix.tobytes()).hexdigest() != checksum:
            raise ValueError("additional short text differs from its manifest")
        bank[slot] = encode(model, prefix, 8192, model.modeling)
    return bank


def block_indices(streams, n, size, length, draw, seed, mechanism=None):
    if n % size or n <= size:
        raise ValueError("the reference prefix must contain whole initial and interior blocks")
    per_stream = n // size
    rng = np.random.default_rng([seed, size, draw])
    count = (length + size - 1) // size
    if mechanism:
        initial = rng.integers(streams)
        if mechanism == "expanded_distinct":
            others = rng.choice(streams - 1, size=count - 1, replace=False)
            others += others >= initial
        else:
            others = rng.integers(streams, size=count - 1)
        source = np.r_[initial, others]
        offset_rng = np.random.default_rng([seed, size, draw, 1])
    else:
        source = rng.integers(streams, size=count)
        offset_rng = rng
    offset = np.r_[0, offset_rng.integers(1, per_stream, size=count - 1)]
    return source * per_stream + offset


def run(args):
    raw = args.protocol.read_bytes()
    protocol, protocol_hash = json.loads(raw), hashlib.sha256(raw).hexdigest()
    manifest = json.loads((args.contexts / "manifest.json").read_text())
    checkpoint = {"dense": MODEL_35_DENSE, "moe": MODEL_35_MOE}[args.tag]
    revision, tokenizer_hash = CHECKPOINTS[checkpoint]
    if (manifest["model_revision"] != CHECKPOINTS[manifest["model"]][0]
            or CHECKPOINTS[manifest["model"]][1] != tokenizer_hash
            or hashlib.sha256((args.model / "tokenizer.json").read_bytes()).hexdigest() != tokenizer_hash
            or manifest["seed"] != protocol["corpus_seed"]):
        raise ValueError("checkpoint, tokenizer or corpus mismatch")
    args.out.mkdir(parents=True, exist_ok=True)
    forecast_hash, library_hash, manifest_hash, state_hash = "", "", "", ""
    seed = protocol["block_seed"]
    reference = json.loads(args.reference_manifest.read_text())
    if manifest["contexts"][:24] != reference["contexts"] or len(reference["contexts"]) != 24:
        raise ValueError("the first 24 streams must reproduce the original corpus")
    if args.stage == "forecast":
        if len(manifest["contexts"]) != 24 or args.size not in (protocol["primary_block_size"], protocol["sensitivity_block_size"]):
            raise ValueError("forecast with the original corpus and a specified protocol block size")
        eligible = range(protocol["synthetic_streams_per_block_size"])
        if bool(args.extra) != (args.mechanism in ("expanded_replace", "expanded_distinct")):
            raise ValueError("an expanded-library draw requires both a mechanism and a short-text directory")
        if args.mechanism == "continuous":
            state_protocol = json.loads(args.state_protocol.read_text())
            if state_protocol["original_protocol_sha256"] != protocol_hash or args.size != protocol["primary_block_size"]:
                raise ValueError("continuous-state draws must match the primary block draws")
            state_hash = hashlib.sha256(args.state_protocol.read_bytes()).hexdigest()
        if args.extra:
            amendment = json.loads(args.library_protocol.read_text())
            extra = json.loads((args.extra / "manifest.json").read_text())
            if (amendment["original_protocol_sha256"] != protocol_hash or args.size != amendment["block_size"]
                    or len(extra["contexts"]) != amendment["additional_reference_prefixes"]
                    or extra["lengths"] != [protocol["calibration_tokens"]] or extra["seed"] != amendment["extra_corpus_seed"]
                    or CHECKPOINTS[extra["model"]][1] != tokenizer_hash):
                raise ValueError("additional reference library differs from its protocol")
            seed = amendment["block_seed"]
            library_hash = hashlib.sha256(args.library_protocol.read_bytes()).hexdigest()
            manifest_hash = hashlib.sha256((args.extra / "manifest.json").read_bytes()).hexdigest()
    else:
        if args.locked is None or args.size is not None:
            raise ValueError("observation requires the frozen forecast file")
        locked = args.locked.read_bytes()
        if (json.loads(locked)["protocol_sha256"] != protocol_hash
                or json.loads(locked)["state_protocol_sha256"] != hashlib.sha256(args.state_protocol.read_bytes()).hexdigest()
                or json.loads(locked)["library_protocol_sha256"] != hashlib.sha256(args.library_protocol.read_bytes()).hexdigest()):
            raise ValueError("frozen predictions refer to a different protocol")
        forecast_hash = hashlib.sha256(locked).hexdigest()
        eligible = protocol["evaluation_ids"]
        records = manifest["contexts"]
        articles = [a for row in records for a in row["article_ids"]]
        if (len(articles) != len(set(articles)) or len({r["token_sha256"] for r in records}) != len(records)
                or [r["id"] for r in records] != list(range(24)) + eligible):
            raise ValueError("evaluation streams must use previously unseen articles and have distinct token hashes")
    if not set(args.ids) <= set(eligible) or len(args.ids) != len(set(args.ids)):
        raise ValueError("invalid stream or draw IDs")

    model = load_model(args.model, checkpoint)
    lengths = protocol["lengths"]
    bank = token_bank = None
    if args.stage == "forecast":
        if args.mechanism == "continuous":
            n = protocol["calibration_tokens"]
            token_bank = np.stack([np.load(args.contexts / f"context-{j:03}.npy", mmap_mode="r")[:n]
                                   for j in protocol["reference_ids"]])
        else:
            bank = reference_library(model, args.contexts, protocol, args.extra)
    for i in args.ids:
        if bank is not None:
            streams, n, width = bank.shape
            indices = block_indices(streams, n, args.size, max(lengths), i, seed, args.mechanism)
            indices = torch.as_tensor(indices, device=bank.device)
            hidden = bank.view(-1, args.size, width).index_select(0, indices).view(-1, width)[:max(lengths)]
            row_id = protocol["synthetic_row_id_offset"] + i
        elif token_bank is not None:
            indices = block_indices(*token_bank.shape, args.size, max(lengths), i, seed)
            tokens = token_bank.reshape(-1, args.size)[indices].reshape(-1)[:max(lengths)]
            hidden = encode(model, tokens, 8192, model.modeling)
            row_id = protocol["synthetic_row_id_offset"] + i
        else:
            tokens = np.load(args.contexts / f"context-{i:03}.npy")
            if len(tokens) != max(lengths) or hashlib.sha256(tokens.tobytes()).hexdigest() != records[i]["token_sha256"]:
                raise ValueError(f"invalid tokens for evaluation stream {i}")
            hidden = encode(model, tokens, 8192, model.modeling)
            row_id = i
        panels = sample_rows(lengths, protocol["strata_per_panel"], row_id)
        marks = measure(model, hidden, panels, "yarn")[..., 0]
        del hidden
        name = args.out / f"{args.tag}-{args.stage}-{args.mechanism or args.size or 0}-{i:03}.npz"
        with name.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f, marks=marks, id=i, lengths=lengths, size=args.size or 0,
                                revision=revision, protocol_sha256=protocol_hash, forecast_sha256=forecast_hash,
                                library_protocol_sha256=library_hash, extra_manifest_sha256=manifest_hash,
                                state_protocol_sha256=state_hash)
        name.with_suffix(".part").replace(name)
        print(name.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["forecast", "observe"])
    parser.add_argument("--tag", choices=["dense", "moe"], required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--contexts", type=Path, required=True)
    parser.add_argument("--reference-manifest", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=Path("data/qwen35-transfer-protocol.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ids", type=int, nargs="+", required=True)
    parser.add_argument("--size", type=int)
    parser.add_argument("--extra", type=Path)
    parser.add_argument("--mechanism", choices=["expanded_replace", "expanded_distinct", "continuous"])
    parser.add_argument("--state-protocol", type=Path, default=Path("data/qwen35-transfer-state-protocol.json"))
    parser.add_argument("--library-protocol", type=Path, default=Path("data/qwen35-transfer-library-protocol.json"))
    parser.add_argument("--locked", type=Path)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with torch.inference_mode():
        run(parser.parse_args())
