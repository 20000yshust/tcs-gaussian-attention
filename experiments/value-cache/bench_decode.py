"""Time a full BF16 Qwen2 greedy decoder with FlashAttention KV or a physically packed V prefix."""
import argparse
import gc
from hashlib import sha256
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import flash_attn
import numpy as np
import torch
import transformers
import triton
from transformers import AutoModelForCausalLM

from evaluate import MODEL, MODEL_REV, SEED
from packed_cache import POLICIES, capture_prefix, storage_bytes
from packed_decode import MixedLayer, build_layers, decoding, next_logits


def nvml_process_bytes():
    try:
        import pynvml as nv
    except ImportError:
        return None
    try:
        nv.nvmlInit()
        uuid = str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
        handle = nv.nvmlDeviceGetHandleByUUID("GPU-" + uuid)
        procs = nv.nvmlDeviceGetComputeRunningProcesses(handle)
        return next((p.usedGpuMemory for p in procs if p.pid == os.getpid()), None)
    except nv.NVMLError:
        return None


def setup(model, prefix, method, steps):
    torch.cuda.synchronize()
    start = time.perf_counter()
    dense = ("bf16", "uniform4", "dense_split", "flash_arena", "dense_arena")
    pairs, queries = capture_prefix(model, prefix, need_scores=method not in dense)
    torch.cuda.synchronize()
    captured = time.perf_counter()
    layers, work = build_layers(model, pairs, queries, method, steps)
    torch.cuda.synchronize()
    packed = time.perf_counter()
    return layers, work, (1000 * (captured - start), 1000 * (packed - captured))


def case(model, batch, length, method, steps, trials, setup_trials):
    gc.collect()
    torch.cuda.empty_cache()
    gen = torch.Generator(device="cuda").manual_seed(SEED + length + batch)
    prefix = torch.randint(model.config.vocab_size, (batch, length), device="cuda", generator=gen)
    initial = torch.randint(model.config.vocab_size, (batch, 1), device="cuda", generator=gen)
    times = []
    for rep in range(setup_trials + 1):
        torch.cuda.reset_peak_memory_stats()
        layers, work, sample = setup(model, prefix, method, steps)
        if rep:
            times.append(sample)
        if rep != setup_trials:
            del layers, work
    setup_peak = torch.cuda.max_memory_allocated()
    total_storage = storage_bytes(t for layer in layers for t in layer.tensors())
    if isinstance(layers[0], MixedLayer):
        prefix_bytes = storage_bytes(t for layer in layers for t in layer.prefix.tensors())
        k_bytes = storage_bytes(layer.prefix.keys for layer in layers)
    else:
        prefix_bytes = total_storage * length // (length + steps)
        k_bytes = prefix_bytes // 2
    del prefix
    gc.collect()
    torch.cuda.empty_cache()
    allocated_with_cache = torch.cuda.memory_allocated()
    seq = torch.full((batch,), length, dtype=torch.int32, device="cuda")
    ids = initial.clone()

    def reset():
        seq.fill_(length)
        ids.copy_(initial)

    def step():
        logits = next_logits(model, ids, seq)
        ids.copy_(logits.argmax(-1, keepdim=True))
        seq.add_(1)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with decoding(model, layers, work, seq), torch.cuda.stream(stream):
        for _ in range(min(3, steps)):
            step()
        reset()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    for _ in range(8):
        reset()
        for _ in range(steps):
            graph.replay()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    samples, wall = [], []
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(trials):
        reset()
        torch.cuda.synchronize()
        running = time.perf_counter()
        start.record()
        for _ in range(steps):
            graph.replay()
        end.record()
        end.synchronize()
        wall.append(1000 * (time.perf_counter() - running) / steps)
        samples.append(start.elapsed_time(end) / steps)
    assert seq.tolist() == [length + steps] * batch
    med = float(np.median(samples))
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.memory_reserved()
    process = nvml_process_bytes()
    free, total = torch.cuda.mem_get_info()
    return dict(batch=batch, prefix_tokens=length, tail_capacity=steps, method=method,
                device_tag=sha256(str(torch.cuda.get_device_properties(0).uuid).encode()).hexdigest()[:16],
                prefix_bytes=prefix_bytes, prefix_k_bytes=k_bytes, prefix_v_bytes=prefix_bytes-k_bytes,
                allocated_cache_bytes=total_storage, tail_bytes=total_storage-prefix_bytes,
                shared_attention_workspace_bytes=storage_bytes(work),
                setup_ms=dict(prefill=[x[0] for x in times], prepare_cache=[x[1] for x in times]),
                model_and_prefill_and_cache_setup_peak_allocated_bytes=setup_peak,
                model_and_cache_allocated_before_graph_bytes=allocated_with_cache,
                model_and_decode_graph_peak_allocated_bytes=peak,
                decode_reserved_bytes=reserved, nvml_process_steady_bytes=process, device_used_bytes=total-free,
                cuda_ms_per_step=samples, median_ms_per_step=med,
                p10_p90_ms=np.quantile(samples, [.1, .9]).tolist(), wall_ms_per_step=wall,
                emitted_tokens_per_second=1000*batch/med)


def combine(parts, output):
    merged = {**parts[0], "measurements": []}
    seen = set()
    for p in parts:
        assert all(merged[k] == p[k] for k in ("model_revision", "torch", "transformers", "triton", "flash_attn"))
        for r in p["measurements"]:
            key = (r["batch"], r["prefix_tokens"], r["method"], r.get("run_id", 1))
            if key in seen:
                raise ValueError(f"Duplicate benchmark case {key}")
            seen.add(key)
            merged["measurements"].append(r)
    output.write_text(json.dumps(merged, indent=2, allow_nan=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--cases", nargs="+", default=["1x512", "1x4096", "8x4096"])
    p.add_argument("--methods", nargs="+", choices=("bf16", "dense_split", "flash_arena", "dense_arena",
                   "two_four_arena", *POLICIES), default=["bf16", "dense_split", "two_full", "mixed_risk",
                   "two_four_risk", "uniform4", "flash_arena", "dense_arena", "two_four_arena"])
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--trials", type=int, default=15)
    p.add_argument("--setup-trials", type=int, default=3)
    p.add_argument("--run-id", type=int, default=1, help="independent process repeat, also varies method order")
    p.add_argument("--merge", type=Path, nargs="+")
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.merge:
        combine([json.loads(path.read_text()) for path in a.merge], a.output)
        return
    if min(a.steps, a.trials, a.setup_trials) < 1:
        p.error("steps and trial counts must be positive")
    if not a.child:
        # CUDA libraries keep per-stream workspaces alive. Fresh workers make whole-model peaks comparable.
        parts = []
        with tempfile.TemporaryDirectory() as scratch:
            part = Path(scratch) / "measurement.json"
            for shape in a.cases:
                methods = a.methods.copy()
                batch, length = map(int, shape.split("x"))
                random.Random(SEED + length + batch + 10007*(a.run_id-1)).shuffle(methods)
                for m in methods:
                    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", "--cases", shape,
                           "--methods", m, "--steps", str(a.steps), "--trials", str(a.trials),
                           "--setup-trials", str(a.setup_trials), "--run-id", str(a.run_id), "--output", str(part)]
                    if a.model_dir:
                        cmd += ["--model-dir", str(a.model_dir)]
                    subprocess.run(cmd, check=True)
                    parts.append(json.loads(part.read_text()))
                    combine(parts, a.output)
        return
    if len(a.cases) != 1 or len(a.methods) != 1:
        p.error("An isolated worker handles one benchmark case")
    torch.set_num_threads(2)
    where = str(a.model_dir) if a.model_dir else MODEL
    model = AutoModelForCausalLM.from_pretrained(where, revision=MODEL_REV, dtype=torch.bfloat16,
                attn_implementation="sdpa", use_safetensors=True).cuda().eval()
    report = dict(model=MODEL, model_revision=MODEL_REV, gpu=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), transformers=transformers.__version__, triton=triton.__version__,
                  flash_attn=flash_attn.__version__, seed=SEED,
                  parameter_bytes=storage_bytes(model.parameters()), isolated_process_per_measurement=True,
                  measurements=[])
    with torch.inference_mode():
        for shape in a.cases:
            batch, length = map(int, shape.split("x"))
            if min(batch, length) < 1 or length + a.steps > model.config.max_position_embeddings:
                p.error("Invalid batch or sequence length")
            methods = a.methods.copy()
            random.Random(SEED + length + batch).shuffle(methods)
            for m in methods:
                row = case(model, batch, length, m, a.steps, a.trials, a.setup_trials)
                row["run_id"] = a.run_id
                report["measurements"].append(row)
                a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                print(shape, m, "ms/step", round(row["median_ms_per_step"], 4),
                      "cache bytes", row["allocated_cache_bytes"], flush=True)


if __name__ == "__main__":
    main()
