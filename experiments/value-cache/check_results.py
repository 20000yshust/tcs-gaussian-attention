"""Recompute the manuscript's cache tables from per-example scores and per-run timings."""
from collections import defaultdict
import json
from math import exp
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parent
METHODS = ("bf16", "two_full", "mixed_risk", "two_four_mass", "two_four_risk",
           "two_four_row_gain", "two_four_mass_gain", "two_four_mass_rmse", "uniform4")


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def joined_rows(original, matched):
    a, b = read(original), read(matched)
    for key in ("model_revision", "revision", "file", "backend", "evaluated"):
        assert a[key] == b[key], key
    rows = []
    for x, y in zip(a["rows"], b["rows"], strict=True):
        for key in ("id", "prefix", "target_tokens", "bf16", "two_four_risk"):
            assert x[key] == y[key], (x["id"], key)
        rows.append({**x, **y})
    assert [r["id"] for r in rows] == list(range(a["evaluated"]))
    return rows


def quality():
    words = joined_rows("packed-lambada-greedy", "matched-lambada-greedy")
    assert len(words) == 5153
    test = {}
    for split in ("test", "valid"):
        for p in (512, 4096):
            name = ("packed-wikitext" if split == "test" else "packed-wikitext-valid") if p == 512 else (
                f"packed-wikitext-{split}-{p}")
            rows = joined_rows(name, f"matched-wikitext-{split}-{p}")
            assert all(r["prefix"] == p and r["target_tokens"] == 128 for r in rows)
            if split == "test":
                test[p] = rows
    print("Method                 Correct   PPL 512   PPL 4096")
    for m in METHODS:
        correct = sum(r[m] for r in words)
        ppl = [exp(mean(r[m]["nll"] for r in test[p])) for p in (512, 4096)]
        print(f"{m:22} {correct:5} {ppl[0]:10.4f} {ppl[1]:10.4f}")
    for m in ("two_full", "two_four_mass", "two_four_row_gain", "uniform4"):
        gains = sum(r["two_four_risk"] > r[m] for r in words)
        losses = sum(r["two_four_risk"] < r[m] for r in words)
        print(f"Pooled minus {m}: {gains} gains, {losses} losses, {(gains-losses)*100/len(words):+.2f} points")


def timing():
    groups = defaultdict(list)
    for r in read("packed-speed")["measurements"]:
        assert r["prefix_bytes"] + r["tail_bytes"] == r["allocated_cache_bytes"]
        assert r["prefix_k_bytes"] + r["prefix_v_bytes"] == r["prefix_bytes"]
        assert len(r["cuda_ms_per_step"]) == 15
        assert median(r["cuda_ms_per_step"]) == r["median_ms_per_step"]
        groups[r["batch"], r["prefix_tokens"], r["method"]].append(r)
    print("Batch x prefix    Flash BF16   Split BF16   Split 2/4 (ms)     Device MiB (split BF16, 2/4)")
    for b, p in ((1,512), (1,4096), (8,4096), (1,16384), (8,16384)):
        configs = [groups[b,p,m] for m in ("flash_arena", "dense_arena", "two_four_arena")]
        runs = 3 if (b,p) in ((1,4096), (8,16384)) else 1
        assert all(len(c) == runs for c in configs)
        assert len({r["device_tag"] for c in configs for r in c}) == 1
        times = [median(r["median_ms_per_step"] for r in c) for c in configs]
        memory = [median(r["device_used_bytes"] for r in c)/2**20 for c in configs[1:]]
        print(f"{b:3} x {p:5}       {times[0]:.3f}        {times[1]:.3f}        {times[2]:.3f}"
              f"                  {memory[0]:.0f}, {memory[1]:.0f}")
    for method in ("dense_arena", "two_four_arena"):
        records = groups[8, 16384, method]
        preparation = [ms for r in records for ms in r["setup_ms"]["prepare_cache"]]
        assert len(preparation) == 9
        prefix_mib = median(r["prefix_bytes"] for r in records) / 2**20
        peak_mib = median(r["model_and_prefill_and_cache_setup_peak_allocated_bytes"] for r in records) / 2**20
        print(f"8 x 16384 {method}: {prefix_mib:.0f} MiB prefix, {peak_mib:.0f} MiB setup peak,"
              f" {median(preparation):.1f} ms preparation")


if __name__ == "__main__":
    quality()
    timing()
