"""Build article-disjoint Qwen token streams from the two WikiText-103 raw training shards."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer


MODEL = "Qwen/Qwen3.8-Flash-Next"
MODEL_REV = "812d96e10a0dd82b69d749e68693698cf6c36daa"
MODEL_35_DENSE = "Qwen/Qwen3.5-27B"
MODEL_35_MOE = "Qwen/Qwen3.5-122B-A10B"
TOKENIZER_35 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
CHECKPOINTS = {
    MODEL: (MODEL_REV, "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"),
    MODEL_35_DENSE: ("81a287ca484a5e71148f5beb7f367bb5286d70f9", TOKENIZER_35),
    MODEL_35_MOE: ("dc4d348443bc740c68e2d77492492c11606384d5", TOKENIZER_35),
}
DATASET = "Salesforce/wikitext"
DATA_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
NATIVE_LIMIT = 262_144
LENGTHS = (2**15, 2**16, NATIVE_LIMIT, 2**19, 1_000_000)


def read_articles(files):
    articles, lines = [], []
    for filename in files:
        for batch in pq.ParquetFile(filename).iter_batches(columns=["text"]):
            for line in batch.column(0).to_pylist():
                line = line.strip()
                if not line:
                    continue
                if re.fullmatch(r"= [^=].*? =", line) and lines:
                    articles.append("\n".join(lines) + "\n\n")
                    lines = []
                lines.append(line)
    if lines:
        articles.append("\n".join(lines) + "\n\n")
    return articles


def build(model, wiki, out, contexts, seed, checkpoint=MODEL, tokens_per_stream=LENGTHS[-1], exclude_manifest=None):
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = model / "tokenizer.json"
    revision, checksum = CHECKPOINTS[checkpoint]
    if hashlib.sha256(tokenizer.read_bytes()).hexdigest() != checksum:
        raise ValueError("tokenizer SHA does not match the requested checkpoint")
    enc = Tokenizer.from_file(str(tokenizer))
    config = json.loads((model / "config.json").read_text())
    if config["text_config"]["max_position_embeddings"] != NATIVE_LIMIT:
        raise ValueError("unexpected checkpoint context limit")
    files = [wiki / f"train-0000{i}-of-00002.parquet" for i in range(2)]
    articles = read_articles(files)
    order = np.random.default_rng(seed).permutation(len(articles))
    if exclude_manifest is not None:
        excluded = json.loads(exclude_manifest.read_text())
        if excluded["dataset_revision"] != DATA_REV or excluded["num_articles"] != len(articles):
            raise ValueError("article IDs must refer to the same corpus revision")
        used = {a for row in excluded["contexts"] for a in row["article_ids"]}
        order = [a for a in order if a not in used]
    offsets = np.random.default_rng([seed, 1])
    stream = np.empty(tokens_per_stream, dtype="<i4")
    record = {
        "model": checkpoint, "model_revision": revision, "dataset": DATASET, "dataset_revision": DATA_REV,
        "dataset_config": "wikitext-103-raw-v1", "split": "train", "seed": seed,
        "num_articles": len(articles), "lengths": LENGTHS if tokens_per_stream == LENGTHS[-1] else [tokens_per_stream],
        "prefix_tokens": [], "contexts": [],
    }
    next_doc = 0
    for i in range(contexts):
        filled = 0
        ids = []
        while filled < len(stream):
            if next_doc == len(order):
                raise ValueError("insufficient unused articles")
            article = int(order[next_doc])
            next_doc += 1
            tokens = enc.encode(articles[article], add_special_tokens=False).ids
            if not ids:
                first_offset = int(offsets.integers(len(tokens)))
                tokens = tokens[first_offset:]
            take = min(len(tokens), len(stream) - filled)
            stream[filled:filled + take] = tokens[:take]
            filled += take
            ids.append(article)
        np.save(out / f"context-{i:03}.npy", stream)
        record["contexts"].append({
            "id": i, "split": "reference" if exclude_manifest is not None or i % 2 == 0 else "evaluation", "article_ids": ids,
            "first_article_offset": first_offset, "last_article_tokens": take,
            "token_sha256": hashlib.sha256(stream.tobytes()).hexdigest(),
        })
    (out / "manifest.json").write_text(json.dumps(record, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--checkpoint", choices=CHECKPOINTS, default=MODEL)
    parser.add_argument("--wiki", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--contexts", type=int, default=24)
    parser.add_argument("--seed", type=int, default=770431)
    parser.add_argument("--tokens-per-stream", type=int, default=LENGTHS[-1])
    parser.add_argument("--exclude-manifest", type=Path, help="exclude these articles and label every output as reference")
    args = parser.parse_args()
    if args.tokens_per_stream < 1:
        parser.error("tokens per stream must be positive")
    if args.contexts < 4 or args.contexts % 2:
        parser.error("specify an even number of contexts for the two splits")
    build(args.model, args.wiki, args.out, args.contexts, args.seed, args.checkpoint,
          args.tokens_per_stream, args.exclude_manifest)
